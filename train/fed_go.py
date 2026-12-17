"""Two-round federated diffusion with personalized, activation-based aggregation.

Run from the project root: python -m train.fl_orthogonal_v2

RESUME_FROM is relative to args.check_path. Use a completed round number to
continue with the next round, or a client checkpoint to continue within a round.
Keep the original FL_ROUNDS and client_epochs schedule. The epoch in a client
checkpoint counts local epochs within that round.

CGoFed (https://github.com/fengjiyuan/cgofed) constrains local gradients on new
tasks. Here each recipient constrains the peer-minus-local parameter delta using
the inputs of its own noise predictor. The peer mean excludes that recipient.
"""

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common_utils import get_diff_model, get_train_scheduler, get_weights
from config import args
from data.data_loder import get_fl_train_dataloader
from train.train_utils import get_ema_model, get_optimizer, get_warmup_steps

FL_ROUNDS = 5
# FL_ROUNDS = 10
# FL_ROUNDS = 2

SHARE = "mid_plus_neighbors"  # "all" or "decoder"
# SHARE = "mid"  # "all" or "decoder"
AGGREGATION = "orthogonal"  # "orthogonal" or "scalar"
REUSE_ONE_SHOT = False  # First round only. Use checkpoints from aligned initializations.
RESUME_FROM = None  # e.g. 3 (after round 3), "3/pre_aggregation", or "3/client2_10.pth".

ORTHO_ENERGY = 0.97  # Minimum share of squared singular values retained per layer.
ORTHO_IMAGES = 1024  # Maximum local images used to build the basis.
ORTHO_PROBE_IMAGES = 1024  # Separate image budget for the fixed local MSE probe.
ORTHO_BETA = 1.0  # Sigmoid scale for RMS activation along each basis direction.
ORTHO_DECAY = 0.98  # Relax mu per communication round since this client's last reset.
ORTHO_TAU = 0.01  # Relative increase in a fixed local denoising MSE probe.
CALIBRATION_BATCH_SIZE = 64  # Forward-pass memory setting. Every calibration image is used.

SHARED_PREFIXES = {
    "all": ("",),
    "decoder": ("up_blocks.", "conv_norm_out.", "conv_out."),
    # "decoder": ("up_blocks.1", "up_blocks.2",),
    "encoder": ("conv_in.", "down_blocks."),
    "mid": ("mid_block.",),
    "mid_plus_neighbors": ("mid_block.", "down_blocks.2.", "up_blocks.0.",),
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


def train_client(model, state, loader, scheduler, client, round_id, epochs, update_step, path=None):
    start_epoch = 0
    resuming = path is not None
    if not resuming and round_id == 1 and REUSE_ONE_SHOT:
        start_epoch, path = first_round_checkpoint(args.check_path, client, epochs)
        if path is None:
            print(f"Round {round_id}, client {client}: no eligible checkpoint, starting from common initialization")

    checkpoint = None
    if path is not None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if resuming:
            start_epoch = int(checkpoint["epoch"])
        state = checkpoint["model"]
        print(f"Round {round_id}, client {client}: reuse {path} (epoch {start_epoch}/{epochs})")

    model.load_state_dict(state)
    model.train()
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

    # Save the training weights before EMA replaces them for aggregation.
    if not resuming or start_epoch < epochs:
        torch.save({
            "epoch": epochs,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update_step": update_step,
        }, args.check_path / str(round_id) / f"client{client}_{epochs}.pth")

    ema.copy_to(model.parameters())
    return cpu_state(model), update_step


def weighted_shared(states, weights, keys):
    representative = states[max(weights, key=weights.get)]
    mixed = {}
    for key in keys:
        ref = representative[key]
        if not ref.is_floating_point():
            mixed[key] = ref
            continue
        dtype = torch.float64 if ref.dtype == torch.float64 else torch.float32
        value = torch.zeros_like(ref, dtype=dtype)
        for client, weight in weights.items():
            value.add_(states[client][key], alpha=weight)
        mixed[key] = value.to(dtype=ref.dtype)
    return mixed


def orthogonal_layers(model, keys):
    shared = set(keys)
    layers = {}
    for name, module in model.named_modules():
        key = f"{name}.weight" if name else "weight"
        supported = isinstance(module, torch.nn.Linear) or (
                isinstance(module, torch.nn.Conv2d) and module.groups == 1
        )
        if key in shared and supported:
            layers[key] = module
    return layers


def activation_rows(module, x):
    """Return the inputs multiplied by one weight row, in weight.flatten(1) order."""
    if isinstance(module, torch.nn.Linear):
        return x.reshape(-1, module.in_features)

    kh, kw = module.kernel_size
    if module.padding == "same":
        ph = module.dilation[0] * (kh - 1)
        pw = module.dilation[1] * (kw - 1)
    elif module.padding == "valid":
        ph = pw = 0
    else:
        ph, pw = 2 * module.padding[0], 2 * module.padding[1]
    if ph or pw:
        pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        mode = "constant" if module.padding_mode == "zeros" else module.padding_mode
        x = F.pad(x, pad, mode=mode)

    patches = F.unfold(x, module.kernel_size, dilation=module.dilation, stride=module.stride)
    return patches.transpose(1, 2).reshape(-1, patches.shape[1])


def collect_grams(model, layers, images, scheduler):
    """Estimate each layer's uncentered second moment over local inputs and uniform time."""
    grams = {}
    row_counts = {}

    def record(key, module, inputs):
        x = inputs[0].detach()
        # Accumulate in at least float32 even during a BF16 forward.
        with torch.autocast(device_type=x.device.type, enabled=False):
            dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            rows = activation_rows(module, x.to(dtype))
            partial = (rows.T @ rows).cpu()
        if key not in grams:
            grams[key] = partial
            row_counts[key] = 0
        else:
            grams[key].add_(partial)
        row_counts[key] += rows.shape[0]

    handles = []

    try:
        for key, module in layers.items():
            handles.append(module.register_forward_pre_hook(
                lambda layer, inputs, key=key: record(key, layer, inputs)
            ))
        xt, t, _ = noisy_calibration_batch(images, scheduler)
        for start in range(0, len(xt), CALIBRATION_BATCH_SIZE):
            stop = start + CALIBRATION_BATCH_SIZE
            with torch.autocast(
                    device_type=xt.device.type, dtype=torch.bfloat16, enabled=args.bf_16
            ):
                model(xt[start:stop], t[start:stop])
    finally:
        for handle in handles:
            handle.remove()
    for key, gram in grams.items():
        gram.div_(row_counts[key])
    return grams


def activation_basis(gram):
    """The eigenvectors are input directions; sqrt(eigenvalue) is their RMS activation."""
    eigenvalues, vectors = torch.linalg.eigh(gram)  # Ascending order.
    eigenvalues.clamp_min_(0)
    cumulative = eigenvalues.flip(0).to(torch.float64).cumsum(0)
    if cumulative[-1].item() == 0:
        return vectors[:, :0], eigenvalues[:0]
    rank = int(torch.searchsorted(cumulative, ORTHO_ENERGY * cumulative[-1]).item()) + 1
    # Keep the same ascending order for the selected vectors and their weights.
    # importance = torch.sigmoid(ORTHO_BETA * eigenvalues[-rank:].sqrt())
    importance = torch.ones_like(eigenvalues[-rank:])
    return vectors[:, -rank:], importance


def local_calibration_data(loader):
    samples = []
    remaining = ORTHO_IMAGES + ORTHO_PROBE_IMAGES
    for x0, *_ in loader:
        batch = x0[:remaining].detach().to("cpu", copy=True)
        samples.append(batch)
        remaining -= len(batch)
        if remaining == 0:
            break
    inputs = torch.cat(samples)

    # Reserve a proportional tail for the probe, with at least one image.
    total_budget = ORTHO_IMAGES + ORTHO_PROBE_IMAGES
    probe_count = max(1, len(inputs) * ORTHO_PROBE_IMAGES // total_budget)
    split = len(inputs) - probe_count
    return inputs[:split], inputs[split:]


def noisy_calibration_batch(images, scheduler):
    t = torch.randint(args.T, (len(images),)).to(args.device)
    noise = torch.randn(images.shape, dtype=images.dtype).to(args.device)
    return scheduler.add_noise(images.to(args.device), noise, t), t, noise


def calibration_loss(model, batch):
    xt, t, noise = batch
    squared_error = torch.zeros((), device=xt.device, dtype=torch.float64)
    for start in range(0, len(xt), CALIBRATION_BATCH_SIZE):
        stop = start + CALIBRATION_BATCH_SIZE
        with torch.autocast(device_type=xt.device.type, dtype=torch.bfloat16, enabled=args.bf_16):
            predicted = model(xt[start:stop], t[start:stop]).sample
        squared_error += F.mse_loss(predicted.float(), noise[start:stop].float(), reduction="sum")
    return squared_error.item() / noise.numel()


def projected_components(grams, state, peer_state, device):
    components = {}
    max_rank = 0
    for key in list(grams):
        gram = grams.pop(key).to(device)
        basis, importance = activation_basis(gram)
        max_rank = max(max_rank, importance.numel())
        delta = (peer_state[key].to(device=device, dtype=gram.dtype)
                 - state[key].to(device=device, dtype=gram.dtype)).flatten(1)
        overlap = ((delta @ basis) * importance) @ basis.T
        components[key] = overlap.reshape_as(state[key]).cpu()
        del gram, basis, importance, delta, overlap
    return components, max_rank


def mix_projected(state, peer_state, components, sim):
    mixed = state.copy()
    for key, overlap in components.items():
        local = state[key].to(overlap.dtype)
        delta = peer_state[key].to(overlap.dtype) - local
        sim = max(sim, 0)
        update = delta -  (1 - sim) * overlap
        global_step = (1 + sim) / 2
        mixed[key] = local.add(update, alpha=global_step).to(state[key].dtype)
    return mixed


def cosine_similarity(state1, state2):
    keys = [k for k in state1 if k in state2 and state1[k].is_floating_point()]

    v1 = torch.cat([state1[k].flatten().float() for k in keys])
    v2 = torch.cat([state2[k].flatten().float() for k in keys])

    return F.cosine_similarity(v1, v2, dim=0).item()


def update_cosine_similarity(peer_state, state, last_state):
    keys = [key for key, value in peer_state.items() if value.is_floating_point()]

    peer_update = torch.cat([
        (peer_state[key].float() - last_state[key].float()).flatten()
        for key in keys
    ])
    local_update = torch.cat([
        (state[key].float() - last_state[key].float()).flatten()
        for key in keys
    ])

    return F.cosine_similarity(peer_update, local_update, dim=0).item()


@torch.no_grad()
def aggregate_orthogonal(model, states, last_states, weights, layers, loaders, scheduler,
                         calibration):
    result = {}
    model.eval()
    for client, state in states.items():
        peer_state = weighted_shared(states, weights, layers)
        if client not in calibration:
            calibration[client] = local_calibration_data(loaders[client])
        basis_images, probe_images = calibration[client]

        probe_batch = noisy_calibration_batch(probe_images, scheduler)

        model.load_state_dict(state)

        grams = collect_grams(model, layers, basis_images, scheduler)

        components, max_rank = projected_components(grams, state, peer_state, args.device)

        reference_loss = calibration_loss(model, probe_batch)

        # mu = ORTHO_DECAY ** (round_id - last_reset[client])
        # mu = 1
        sim = update_cosine_similarity(peer_state, state, last_states[client])
        mu = min(1 - sim, 1)
        candidate = mix_projected(state, peer_state, components, mu)
        model.load_state_dict(candidate)
        change = (calibration_loss(model, probe_batch) - reference_loss) / max(reference_loss, 1e-12)

        result[client] = candidate

        print(
            f"client {client}: sim={sim:.4f}, max_layer_rank={max_rank}, "
            f"basis_images={len(basis_images)}, "
            f"probe_images={len(probe_images)}, "
            f"local_probe_mse_change={change:+.2%} "
            f"State Similarity local vs candidate: {cosine_similarity(state, candidate):+.2%}"
        )
    return result


def load_states(folder, clients):
    return {
        k: torch.load(folder / f"client{k}.pth", map_location="cpu", weights_only=True)
        for k in clients
    }


def resume_point(path):
    # Return the last completed round and the optional checkpoint within the next one.
    if path.parent.name in ("pre_aggregation", "after_aggregation"):
        path = path.parent
    if path.name in ("after_aggregation", "round.pth"):
        path = path.parent
    if path.name.isdecimal():
        return path, None
    return path.parent.parent / str(int(path.parent.name) - 1), path


def main():
    start_round = 1
    resume = None
    base_epochs, extra_epochs = divmod(args.client_epochs, FL_ROUNDS)
    client_loaders = get_fl_train_dataloader()
    clients = range(args.num_clients)
    num_clients_per_round = math.ceil(args.num_clients * args.client_selected_ratio)

    scheduler = get_train_scheduler()
    model = get_diff_model()
    initial = cpu_state(model)
    states = dict.fromkeys(clients, initial)
    steps = dict.fromkeys(clients, 0)
    keys = tuple(key for key in initial if key.startswith(SHARED_PREFIXES[SHARE]))
    del initial

    calibration = {}
    layers = orthogonal_layers(model, keys)

    if RESUME_FROM is not None:
        previous, resume = resume_point(args.check_path / str(RESUME_FROM))
        start_round = int(previous.name) + 1
        if start_round > 1:
            states = load_states(previous / "after_aggregation", clients)
            saved = torch.load(previous / "round.pth", map_location="cpu", weights_only=True)
            steps = saved["steps"]
            calibration = saved["calibration"]

    for round_id in range(start_round, FL_ROUNDS + 1):
        round_dir = args.check_path / str(round_id)
        round_dir.mkdir(parents=True, exist_ok=True)
        before = round_dir / "pre_aggregation"
        epochs = base_epochs + int(round_id <= extra_epochs)
        paths = {}

        selected = np.random.choice(args.num_clients, size=num_clients_per_round, replace=False)
        raw = np.asarray(get_weights(selected, client_loaders), dtype=float)
        weights = dict(zip(selected.tolist(), (raw / raw.sum()).tolist()))

        print(f"Round {round_id}/{FL_ROUNDS}: clients={list(weights)}, local epochs={epochs}")
        last_states = states.copy()
        if resume is not None and resume.name in ("pre_aggregation", "pre.pth"):
            states = load_states(resume.parent / "pre_aggregation", clients)
            saved = torch.load(resume.parent / "pre.pth", map_location="cpu", weights_only=True)
            steps = saved["steps"]
        else:
            for client in weights:
                states[client], steps[client] = train_client(
                    model, states[client], client_loaders[client], scheduler, client, round_id, epochs,
                    steps[client], paths.get(client)
                )

            before.mkdir(parents=True, exist_ok=True)
            for k, state in states.items():
                torch.save(state, before / f"client{k}.pth")
            torch.save({"steps": steps,}, round_dir / "pre.pth")
            print(f"Saved {len(states)} pre-aggregation models in {before}")
        resume = None

        states = aggregate_orthogonal(
            model, states, last_states, weights, layers, client_loaders, scheduler,
            calibration,
        )

        after = round_dir / "after_aggregation"
        after.mkdir(parents=True, exist_ok=True)
        for k, state in states.items():
            torch.save(state, after / f"client{k}.pth")

        torch.save({"steps": steps, "calibration": calibration, },
                   round_dir / "round.pth")

if __name__ == "__main__":
    main()
