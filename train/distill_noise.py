from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F
from tqdm import tqdm
from common_utils import get_diff_model, get_train_scheduler, get_weights
from config import args
from data.data_loder import get_fl_train_dataloader
from synthesis.syn_utils import load_trained_model
from train.train_utils import get_ema_model, get_optimizer, weight_aggregate


def select_pending(remaining, bs, temperature):
    """Select up to bs different eligible slots. Randomize ties at temperature 0."""
    eligible = torch.where(remaining > 0)[0]
    if len(eligible) <= bs:
        return eligible
    if temperature == 0:
        eligible = eligible[torch.randperm(len(eligible))]
        score = remaining[eligible]
        return eligible[score.topk(bs, sorted=False).indices]
    else:
        probs = torch.softmax(remaining[eligible].double() / temperature, dim=0)
        selected = torch.multinomial(probs, bs, replacement=False)
        return eligible[selected]


def draw_destinations(times, floor, mode, limit):
    distance = times - floor
    if mode == "ddpm_one":
        return times - distance.clamp(max=1)

    bounded = mode != "ddim_grid"
    distance = distance.clamp(max=limit) if bounded else distance
    dest = times.clone()
    for n in distance.unique().tolist():
        if n > 0:
            rows = torch.where(distance == n)[0]
            jump = torch.randint(0 if bounded else 1, n + 1, (len(rows),))
            dest[rows] -= jump
    return dest


def ddim_step(x, eps, now, dest, alpha):
    a = alpha[now.to(x.device)].view(-1, 1, 1, 1)
    b = alpha[dest.to(x.device)].view(-1, 1, 1, 1)
    x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
    return b.sqrt() * x0 + (1 - b).sqrt() * eps


def advance(teacher, scheduler, x, times, dest, eps, mode, grid, alpha):
    out = x.clone()
    if mode == "ddim_bounded":
        rows = torch.where(times > dest)[0]
        if len(rows):
            out[rows] = ddim_step(x[rows], eps[rows], times[rows], dest[rows], alpha)
        return out

    now = times.clone()
    if mode == "ddim_grid":
        for boundary in grid[1:]:
            rows = torch.where((now > boundary) & (now > dest))[0]
            if not len(rows):
                continue
            t = now[rows]
            next_t = dest[rows].clamp_min(boundary)
            step_eps = eps[rows]
            # find samples that has stepped once through eps
            moved = torch.where(t != times[rows])[0]
            if len(moved):
                step_eps[moved] = teacher(out[rows[moved]], t[moved].to(x.device)).sample
            out[rows] = ddim_step(out[rows], step_eps, t, next_t, alpha)
            now[rows] = next_t
        return out

    # Diffusers' DDPM step takes a scalar t. The U-Net can process mixed t together.
    for offset in range(int((times - dest).max())):
        rows = torch.where(now > dest)[0]
        t = now[rows]
        active_x = out[rows]
        step_eps = eps[rows] if offset == 0 else teacher(active_x, t.to(x.device)).sample
        for timestep in t.unique().tolist():
            group = torch.where(t == timestep)[0]
            out[rows[group]] = scheduler.step(step_eps[group], timestep, active_x[group]).prev_sample
        now[rows] -= 1
    return out


@dataclass(frozen=True)
class PoolSettings:
    bs: int
    temperature: float
    limit: int | None
    scheduler: object
    grid: list[int]
    alpha: torch.Tensor


class ClientPool:
    """Images live on the model device. Slot indices and timestep bookkeeping live on CPU."""

    def __init__(self, teacher, x, current_t, target_t, settings):
        self.settings = settings
        self.teacher = teacher
        self.x = x
        self.current_t = current_t
        self.target_t = target_t
        self.initialized = torch.equal(current_t, target_t)
        self.ready = None
        self.used = 0

    @torch.no_grad()
    def update(self, slots, floor, mode, *, recycle=False):
        cfg = self.settings
        xt = self.x[slots]
        times = self.current_t[slots]
        teacher_eps = self.teacher(xt, times.to(xt.device)).sample
        dest = draw_destinations(times, floor, mode, cfg.limit)
        if not torch.equal(times, dest):
            self.x[slots] = advance(
                self.teacher, cfg.scheduler, xt, times, dest, teacher_eps, mode, cfg.grid, cfg.alpha,
            )
            self.current_t[slots] = dest

        if recycle:
            # A state at t=0 is supervised once before its slot receives fresh noise.
            zeros = torch.where(times == 0)[0]
            if len(zeros):
                self.x[slots[zeros]] = torch.randn_like(xt[zeros])
                self.current_t[slots[zeros]] = cfg.grid[0]
        return xt, times, teacher_eps

    def warm_up(self, remain_steps, mode, client):
        # denoise all samples from T to remain_steps
        cfg = self.settings
        floor = (self.target_t + remain_steps).clamp_max(cfg.grid[0])
        work = int((self.current_t - floor).clamp_min(0).sum())
        updates = 0
        with tqdm(total=work, desc=f"Warmup client {client}", unit="timestep", mininterval=30) as bar:
            while True:
                slots = select_pending(self.current_t - floor, cfg.bs, cfg.temperature)
                if not len(slots):
                    break
                before = self.current_t[slots]
                self.update(slots, floor[slots], mode)
                bar.update(int((before - self.current_t[slots]).sum()))
                updates += 1
        print(f"Client {client}: {updates} warmup batches, "
              f"max remaining={int((self.current_t - self.target_t).max())}, remain_steps={remain_steps}")
        self.initialized = torch.equal(self.current_t, self.target_t)

    def refill(self, building, mode):
        bs = self.settings.bs
        if building and not self.initialized:
            remaining = self.current_t - self.target_t
            slots = select_pending(remaining, bs, self.settings.temperature)
            # The last unfinished slots may not fill a batch. Completed rows supply
            # valid supervision too.
            if len(slots) < bs:
                done = torch.where(remaining == 0)[0]
                extra = done[torch.randperm(len(done))[:bs - len(slots)]]
                slots = torch.cat((slots, extra))
            slots = slots[torch.randperm(bs)]
        else:
            slots = torch.randperm(len(self.current_t))[:bs]

        if building:
            floor = self.target_t[slots]
        else:
            floor = torch.zeros(bs, dtype=torch.long)

        self.ready = self.update(slots, floor, mode, recycle=not building)
        self.used = 0
        if building and not self.initialized:
            self.initialized = torch.equal(self.current_t, self.target_t)


@torch.no_grad()
def sample_batch(pools, weights, building, mode):
    bs = pools[0].settings.bs
    owners = torch.multinomial(weights, bs, replacement=True)
    example = pools[0].x
    batch_x = example.new_empty((bs, *example.shape[1:]))
    batch_t = torch.empty(bs, device=example.device, dtype=torch.long)
    batch_eps = torch.empty_like(batch_x)
    for client, pool in enumerate(pools):
        rows = torch.where(owners == client)[0]
        while len(rows):
            xt, times, eps = pool.ready
            count = min(len(rows), bs - pool.used)
            take = slice(pool.used, pool.used + count)
            out = rows[:count]
            batch_x[out] = xt[take]
            batch_t[out] = times[take].to(batch_t.device)
            batch_eps[out] = eps[take]
            pool.used += count
            rows = rows[count:]
            if pool.used == bs:
                pool.refill(building, mode)
    return batch_x, batch_t, batch_eps


def prepare_pools(args, teachers, sizes, remain_steps, cfg, device):
    path = args.check_path / 'phase_1.pth'

    if path.is_file():
        # load saved pools
        saved_pools = torch.load(path, map_location="cpu", weights_only=True)
        pools = [ClientPool(teacher, x.to(device), t, target, cfg)
                 for teacher, (x, t, target) in zip(teachers, saved_pools)]
        print(f"Loaded warmup at remain_steps={remain_steps} from {path.name}")
        return pools

    # create pools from scratch
    pools = []
    shape = (args.image_channel, args.image_size, args.image_size)
    for client, size in enumerate(sizes.tolist()):
        target = torch.randint(args.T, (size,), device="cpu")
        t = torch.full_like(target, cfg.grid[0])
        x = torch.randn((size, *shape), device=device)
        pool = ClientPool(teachers[client], x, t, target, cfg)
        pool.warm_up(remain_steps, warmup_mode, client)
        pools.append(pool)

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save([(p.x, p.current_t, p.target_t) for p in pools], path)
    return pools

"""
warmup_mode = "ddim_bounded"
init_train_mode = "ddim_bounded"
train_mode = "ddim_bounded"
max_ddpm_steps = 10  # Inclusive maximum for either bounded mode.
ddim_steps = 50  # Number of grid intervals for ddim_grid.
remain_ratio = 0.3  # R = round(remain_ratio * T).
tau = 0.0  # 0 优先选剩余距离最大者，同分随机；正数为 softmax 温度（单位为时间步）。
fid: 20.95


"""

warmup_mode = "ddim_bounded"
init_train_mode = "ddim_bounded"
train_mode = "ddim_bounded"
max_ddpm_steps = 10  # Inclusive maximum for either bounded mode.
ddim_steps = 50  # Number of grid intervals for ddim_grid.
remain_ratio = 0.3  # R = round(remain_ratio * T).
tau = 0.0  # 0 优先选剩余距离最大者，同分随机；正数为 softmax 温度（单位为时间步）。

pool_size = 50_000
distill_epochs = 100  # 只计阶段 3；阶段 2 的学生更新另外累计。
init_client_opt = "fed_avg"

if __name__ == "__main__":
    bs = args.cl_batchsize
    args.lr = 2e-4
    steps = pool_size // bs // 2

    modes = (warmup_mode, init_train_mode, train_mode)
    if any(m not in {"ddpm_one", "ddim_grid", "ddim_bounded", "ddpm_bounded"} for m in modes):
        raise ValueError(f"Unknown update mode in {modes}")

    device = args.device
    last = args.T - 1
    scheduler = get_train_scheduler()
    clients = list(range(args.num_clients))
    teachers = [load_trained_model(f"client{c}_os").to(device).eval().requires_grad_(False)
                for c in clients]
    loaders = get_fl_train_dataloader()
    weights = torch.as_tensor(get_weights(clients, loaders), dtype=torch.float64, device="cpu")
    del loaders

    # init student model
    student = get_diff_model()
    if init_client_opt == "fed_avg":
        state = None
        for client, teacher in enumerate(teachers):
            state = weight_aggregate(state, teacher.state_dict(), weights[client].float())
        student.load_state_dict(state)
        del state
    elif init_client_opt == "data_max":
        student.load_state_dict(teachers[int(weights.argmax())].state_dict())
    elif init_client_opt == "random":
        student.load_state_dict(random.choice(teachers).state_dict())
    else:
        raise ValueError(f"Unknown student initialization: {init_client_opt}")

    optimizer = get_optimizer(student)
    ema = get_ema_model(student)
    # TODO warmup/衰减
    for group in optimizer.param_groups:
        group["lr"] = args.lr

    grid = [last - i * last // ddim_steps for i in range(ddim_steps + 1)] if ddim_steps else [last]
    alpha = scheduler.alphas_cumprod.to(device)
    cfg = PoolSettings(bs, tau, max_ddpm_steps, scheduler, grid, alpha)

    sizes = (weights * pool_size).floor().long()
    if (sizes < bs).any():
        raise ValueError(f"Every client needs at least {bs} slots. Got {sizes.tolist()}.")
    remain_steps = round(remain_ratio * args.T)

    student.train()
    update_step = 0


    def train_step(building, mode):
        x, t, eps = sample_batch(pools, weights, building, mode)
        optimizer.zero_grad()
        loss = F.mse_loss(student(x, t).sample, eps)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()
        ema.step(student.parameters())
        return loss.detach()


    # Phase 2, training student while denoising all samples from remain_steps to target_t
    phase2_path = args.check_path / "phase2.pth"
    if phase2_path.is_file():
        saved = torch.load(phase2_path, map_location="cpu", weights_only=True)
        pools = []
        for teacher, (x, t, target, ready, used) in zip(teachers, saved["pools"]):
            pool = ClientPool(teacher, x.to(device), t, target, cfg)
            ready_x, ready_t, ready_eps = ready
            pool.ready = ready_x.to(device), ready_t, ready_eps.to(device)
            pool.used = used
            pools.append(pool)
        student.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(saved["ema"])
        ema.to(device)
        update_step = saved["update_step"]
        del saved
        print(f"Loaded Phase 2 from {phase2_path}")
    else:
        # Phase 1, denoise until each sample has at most remain_steps left
        pools = prepare_pools(args, teachers, sizes, remain_steps, cfg, device)
        building = any(not p.initialized for p in pools)
        first_mode = init_train_mode if building else train_mode
        for pool in pools:
            pool.refill(building, first_mode)

        # Phase 2, training student while denoising all samples
        # from at most remain_steps to target_t
        with tqdm(desc="Student training in pool initialization", unit="batch", mininterval=60) as bar:
            while building:
                train_step(True, init_train_mode)
                update_step += 1
                bar.update()
                building = any(not p.initialized for p in pools)
        torch.save({
            "pools": [(p.x, p.current_t, p.target_t, p.ready, p.used) for p in pools],
            "model": student.state_dict(), "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(), "update_step": update_step,
        }, phase2_path)
        print(f"Saved Phase 2 to {phase2_path}")

    # Phase 3, training student using pools
    init_updates = update_step
    print(f"All pools initialized. Student updates {init_updates} stepsduring initialization")
    method = (f"distill_{init_client_opt}_pool{pool_size}_R{remain_steps}_tau{tau:g}"
              f"_warm-{warmup_mode}_init-{init_train_mode}_train-{train_mode}"
              f"_max{max_ddpm_steps}")

    for epoch in range(1, distill_epochs + 1):
        total_loss = torch.zeros((), device=device)
        for _ in range(steps):
            total_loss += train_step(False, train_mode)
            update_step += 1
        print(f"{method} - Epoch {epoch}: Loss = {total_loss.item() / steps:.6f}")
        if epoch % 50 == 0 or epoch == distill_epochs:
            torch.save({
                "epoch": epoch,
                "update_step": update_step,
                "model": student.state_dict(), "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, args.check_path / f"{method}_{epoch}.pth")

    ema.copy_to(student.parameters())
    torch.save(student.state_dict(), args.model_path / f"{method}.pth")
