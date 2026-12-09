"""Two-round federated diffusion training. Run from the project root as train.fl."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common_utils import get_diff_model, get_train_scheduler, get_weights
from config import args
from data.data_loder import get_fl_train_dataloader
from train.train_utils import get_ema_model, get_optimizer, get_warmup_steps

FL_ROUNDS = 2
SHARE = "all"  # "all" or "decoder"
PEER_FRACTION = 0.25  # None: FedAvg weights; 0.1: 90% self, 10% peers
REUSE_ONE_SHOT = True  # First round only. Use checkpoints from aligned initializations.

SHARED_PREFIXES = {
    "all": ("",),
    "decoder": ("conv_in.", "time_embedding.", "down_blocks.",)
}


def first_round_checkpoint(root, client, end_epoch):
    method = f"client{client}_os"
    prefix = f"{method}_"
    candidates = {}
    for path in (Path(root.parent) / method).glob(f"{prefix}*.pth"):
        suffix = path.stem[len(prefix):]
        if suffix.isdecimal() and 0 < int(suffix) <= end_epoch:
            candidates[int(suffix)] = path
    if candidates:
        epoch = max(candidates)
        return epoch, candidates[epoch]
    return 0, None


def cpu_state(model):
    # Every client needs a snapshot independent of the reusable training model.
    return {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}


def train_client(model, state, loader, scheduler, client, round_id, epochs, update_step):
    start_epoch, path = (0, None)
    if round_id == 1 and REUSE_ONE_SHOT:
        start_epoch, path = first_round_checkpoint(args.check_path, client, epochs)
        if path is None:
            print(f"Round 1, client {client}: no eligible checkpoint, starting from common initialization")

    checkpoint = None
    if path is not None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if int(checkpoint["epoch"]) != start_epoch:
            raise ValueError(f"Epoch in {path} differs from its filename")
        state = checkpoint["model"]
        print(f"Round {round_id}, client {client}: reuse {path} (epoch {start_epoch}/{epochs})")

    model.load_state_dict(state)
    model.train()
    # Fresh Adam/EMA after communication; a one-shot checkpoint resumes both.
    optimizer = get_optimizer(model)
    ema = get_ema_model(model)
    if checkpoint is not None:
        ema.load_state_dict(checkpoint["ema"])
        ema.to(device=args.device)
        optimizer.load_state_dict(checkpoint["optimizer"])
        update_step = int(checkpoint["update_step"])
        del checkpoint
    del state

    warmup_steps = max(1, get_warmup_steps(loader))
    for epoch in range(start_epoch + 1, epochs + 1):
        total_loss = 0.0
        for x0, *_ in loader:
            x0 = x0.to(args.device)
            t = torch.randint(args.T, (x0.shape[0],), device=x0.device)
            noise = torch.randn_like(x0)
            xt = scheduler.add_noise(x0, noise, t)
            with torch.autocast(device_type=x0.device.type, dtype=torch.bfloat16, enabled=args.bf_16):
                noise_pred = model(xt, t).sample
            loss = F.mse_loss(noise_pred.float(), noise.float())

            update_step += 1
            lr = args.lr * min(update_step / warmup_steps, 1.0)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.step(model.parameters())
            total_loss += loss.detach().item()

        print(f"Round {round_id}, client {client}, epoch {epoch}/{epochs}: "
              f"loss={total_loss / len(loader):.4f}")

    ema.copy_to(model.parameters())
    return cpu_state(model), update_step


def weighted_shared(states, weights, keys):
    """Average the selected keys on CPU. The caller supplies normalized weights."""
    representative = states[max(weights, key=weights.get)]
    mixed = {}
    for key in keys:
        ref = representative[key]
        if not ref.is_floating_point():
            mixed[key] = ref  # A discrete buffer follows the largest contributor.
            continue
        dtype = torch.float64 if ref.dtype == torch.float64 else torch.float32
        value = torch.zeros_like(ref, dtype=dtype)
        for client, weight in weights.items():
            value.add_(states[client][key], alpha=weight)
        mixed[key] = value.to(dtype=ref.dtype)
    return mixed


def aggregate_round(states, weights, keys, peer_fraction):
    """All recipients read the same snapshot of the just-finished local models."""
    if peer_fraction is None:
        shared = weighted_shared(states, weights, keys)
        return {client: state | shared for client, state in states.items()}

    if peer_fraction == 0:
        return states
    result = {}
    for client, state in states.items():
        others = {k: w for k, w in weights.items() if k != client}
        if not others:
            result[client] = state
            continue
        total = sum(others.values())
        coeffs = {k: peer_fraction * w / total for k, w in others.items()}
        coeffs[client] = 1.0 - peer_fraction
        result[client] = state | weighted_shared(states, coeffs, keys)
    return result


def main():
    if not 0 < args.client_selected_ratio <= 1 or args.num_clients < 1:
        raise ValueError("Need at least one client and client_selected_ratio in (0, 1]")
    if not 1 <= FL_ROUNDS <= args.client_epochs:
        raise ValueError("FL_ROUNDS must be between 1 and client_epochs")
    if PEER_FRACTION is not None and not 0 <= PEER_FRACTION <= 1:
        raise ValueError("PEER_FRACTION must be None or in [0, 1]")

    client_loaders = get_fl_train_dataloader()
    clients = range(args.num_clients)
    if any(len(client_loaders[k]) == 0 for k in clients):
        raise ValueError("Found an empty client loader")
    per_round = math.ceil(args.num_clients * args.client_selected_ratio)
    base_epochs, extra_epochs = divmod(args.client_epochs, FL_ROUNDS)

    scheduler = get_train_scheduler()
    model = get_diff_model()
    initial = cpu_state(model)
    states = dict.fromkeys(clients, initial)
    steps = dict.fromkeys(clients, 0)
    keys = tuple(key for key in initial if key.startswith(SHARED_PREFIXES[SHARE]))
    if not keys:
        raise ValueError(f"No state keys match SHARE={SHARE!r}")
    del initial

    output = Path(args.model_path)
    rule = "avg" if PEER_FRACTION is None else f"peer{PEER_FRACTION}"
    folder = output / f"{args.method}_{SHARE}_{rule}"
    for round_id in range(1, FL_ROUNDS + 1):
        epochs = base_epochs + int(round_id <= extra_epochs)
        selected = np.random.choice(args.num_clients, size=per_round, replace=False)
        raw = np.asarray(get_weights(selected, client_loaders), dtype=float)
        if raw.shape != (per_round,) or not np.all(np.isfinite(raw) & (raw > 0)):
            raise ValueError("get_weights must return one positive finite weight per selected client")
        weights = dict(zip(selected.tolist(), (raw / raw.sum()).tolist()))
        print(f"Round {round_id}/{FL_ROUNDS}: clients={selected.tolist()}, local epochs={epochs}")

        for k in weights:
            states[k], steps[k] = train_client(
                model, states[k], client_loaders[k], scheduler, k, round_id, epochs, steps[k]
            )
        if round_id == FL_ROUNDS:
            before = folder / "pre_aggregation"
            before.mkdir(parents=True, exist_ok=True)
            for k, state in states.items():
                torch.save(state, before / f"client{k}.pth")
            print(f"Saved {len(states)} pre-aggregation models in {before}")
        # Broadcast to every client. Only this round's participants contribute updates.
        states = aggregate_round(states, weights, keys, PEER_FRACTION)

    if SHARE == "all" and PEER_FRACTION is None:
        path = output / f"{args.method}.pth"
        torch.save(states[0], path)
        print(f"Saved global EMA weights to {path}")
    else:
        for k, state in states.items():
            torch.save(state, folder / f"client{k}.pth")
        print(f"Saved {len(states)} personalized EMA models in {folder}")


if __name__ == "__main__":
    main()
