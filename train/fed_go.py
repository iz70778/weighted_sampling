"""Two-round federated diffusion training. Run as python -m train.fl_orthogonal."""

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
SHARE = "all"               # "all" or "decoder"
AGGREGATION = "orthogonal"  # "orthogonal" or "scalar"
PEER_FRACTION = 0.25        # Scalar baseline only. None selects FedAvg.
REUSE_ONE_SHOT = True       # First round only. Use checkpoints from aligned initializations.

GLOBAL_STEP = 1.0
ORTHO_STRICT = False
ORTHO_ENERGY = 0.97
ORTHO_MAX_RANK = 512
ORTHO_ACTIVATIONS = 256
ORTHO_IMAGES = 128            # Up to this many images each for the basis and probe.
ORTHO_BETA = 1.0
ORTHO_DECAY = 0.98
ORTHO_TAU = 0.01            # Relative increase in a fixed local denoising MSE probe.

SHARED_PREFIXES = {
    "all": ("",),
    "decoder": ("conv_in.", "time_embedding.", "down_blocks."),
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


def sample_activation_rows(module, inputs, output, generator):
    if isinstance(module, torch.nn.Linear):
        rows = inputs.reshape(-1, module.in_features)
        indices = torch.randint(len(rows), (ORTHO_ACTIVATIONS,), generator=generator)
        return rows.index_select(0, indices.to(rows.device))

    # Gather only sampled receptive fields, in the same C, KH, KW order as weight.
    kh, kw = module.kernel_size
    dh, dw = module.dilation
    sh, sw = module.stride
    if module.padding == "same":
        ph, pw = dh * (kh - 1), dw * (kw - 1)
        padding = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
    elif module.padding == "valid":
        padding = (0, 0, 0, 0)
    else:
        ph, pw = module.padding
        padding = (pw, pw, ph, ph)
    if any(padding):
        mode = "constant" if module.padding_mode == "zeros" else module.padding_mode
        inputs = F.pad(inputs, padding, mode=mode)

    height, width = output.shape[-2:]
    locations = torch.randint(
        inputs.shape[0] * height * width, (ORTHO_ACTIVATIONS,), generator=generator
    ).to(inputs.device)
    batches = locations // (height * width)
    rows = (locations // width % height) * sh
    cols = (locations % width) * sw
    rows = rows[:, None, None] + dh * torch.arange(kh, device=inputs.device)[None, :, None]
    cols = cols[:, None, None] + dw * torch.arange(kw, device=inputs.device)[None, None, :]
    patches = inputs.permute(0, 2, 3, 1)[batches[:, None, None], rows, cols]
    return patches.permute(0, 3, 1, 2).reshape(len(locations), -1)


def activation_basis(rows):
    _, singular, right = np.linalg.svd(rows, full_matrices=False)
    tolerance = max(rows.shape) * np.finfo(rows.dtype).eps * singular[0]
    numeric_rank = np.count_nonzero(singular > tolerance)
    energy = singular[:numeric_rank].astype(np.float64) ** 2
    cumulative = energy.cumsum()
    rank = 0
    if numeric_rank:
        rank = min(
            int(np.searchsorted(cumulative, ORTHO_ENERGY * cumulative[-1])) + 1,
            numeric_rank,
            ORTHO_MAX_RANK,
        )
    basis = right[:rank].T.copy()
    importance = np.ones(rank, dtype=rows.dtype)
    if not ORTHO_STRICT:
        importance = 1.0 / (1.0 + np.exp(-ORTHO_BETA * singular[:rank]))
    return basis, importance


def project_delta(delta, basis, importance, mu):
    return delta - mu * (((delta @ basis) * importance) @ basis.T)


def local_calibration_data(loader):
    samples = []
    remaining = 2 * ORTHO_IMAGES
    for x0, *_ in loader:
        batch = x0[:remaining].detach().to("cpu", copy=True)
        samples.append(batch)
        remaining -= len(batch)
        if remaining == 0:
            break
    inputs = torch.cat(samples)
    basis_images, probe_images = inputs[::2], inputs[1::2]
    if len(probe_images) == 0:
        probe_images = basis_images
    return basis_images, probe_images


def noisy_calibration_batch(images, scheduler, generator):
    t = torch.randint(args.T, (len(images),), generator=generator).to(args.device)
    noise = torch.randn(images.shape, generator=generator, dtype=images.dtype).to(args.device)
    return scheduler.add_noise(images.to(args.device), noise, t), t, noise


def calibration_loss(model, batch):
    xt, t, noise = batch
    with torch.autocast(device_type=xt.device.type, dtype=torch.bfloat16, enabled=args.bf_16):
        predicted = model(xt, t).sample
    return F.mse_loss(predicted.float(), noise.float()).item()


@torch.no_grad()
def aggregate_orthogonal(model, states, weights, layers, loaders, scheduler,
                         calibration, last_reset, round_id):
    result = {}
    model.eval()
    for client, state in states.items():
        peers = {k: w for k, w in weights.items() if k != client}
        if not peers or GLOBAL_STEP == 0:
            result[client] = state
            continue

        total = sum(peers.values())
        peer_state = weighted_shared(states, {k: w / total for k, w in peers.items()}, layers)
        if client not in calibration:
            calibration[client] = local_calibration_data(loaders[client])
        generator = torch.Generator().manual_seed(7919 + client)
        basis_batch, probe_batch = (
            noisy_calibration_batch(images, scheduler, generator) for images in calibration[client]
        )
        model.load_state_dict(state)

        rows = {}

        def record(key, module, inputs, output):
            if key not in rows:
                sampled = sample_activation_rows(module, inputs[0], output, generator)
                rows[key] = sampled.to(device="cpu", dtype=torch.float32).numpy()

        hooks = [
            module.register_forward_hook(
                lambda module, inputs, output, key=key: record(key, module, inputs, output)
            )
            for key, module in layers.items()
        ]
        try:
            calibration_loss(model, basis_batch)
        finally:
            for hook in hooks:
                hook.remove()
        bases = {key: activation_basis(value) for key, value in rows.items()}
        rows.clear()
        reference_loss = calibration_loss(model, probe_batch)

        def mix(mu):
            mixed = {}
            sent_sq = applied_sq = 0.0
            for key, (basis, importance) in bases.items():
                ref = state[key]
                dtype = torch.float64 if ref.dtype == torch.float64 else torch.float32
                local = ref.to(dtype=dtype)
                delta = (peer_state[key].to(dtype=dtype) - local).flatten(1).numpy()
                update = project_delta(delta, basis, importance, mu)
                sent_sq += np.vdot(delta, delta).item()
                applied_sq += np.vdot(update, update).item()
                shift = torch.from_numpy(update).reshape_as(ref)
                mixed[key] = local.add(shift, alpha=GLOBAL_STEP).to(dtype=ref.dtype)
            ratio = GLOBAL_STEP * math.sqrt(applied_sq / sent_sq) if sent_sq else 0.0
            return state | mixed, ratio

        mu = 1.0 if ORTHO_STRICT else ORTHO_DECAY ** (round_id - last_reset[client])
        candidate, ratio = mix(mu)
        model.load_state_dict(candidate)
        change = (calibration_loss(model, probe_batch) - reference_loss) / max(reference_loss, 1e-12)
        if not ORTHO_STRICT and change >= ORTHO_TAU:
            last_reset[client] = round_id
            if mu < 1.0:
                mu = 1.0
                candidate, ratio = mix(mu)
                model.load_state_dict(candidate)
                change = (calibration_loss(model, probe_batch) - reference_loss) / max(reference_loss, 1e-12)
        result[client] = candidate
        print(
            f"Round {round_id}, client {client}: mu={mu:.4f}, "
            f"accepted_delta_norm={ratio:.3f}, local_probe_mse_change={change:+.2%}"
        )
    return result


def main():
    if not 0 < args.client_selected_ratio <= 1 or args.num_clients < 1:
        raise ValueError("Need at least one client and client_selected_ratio in (0, 1]")
    if not 1 <= FL_ROUNDS <= args.client_epochs:
        raise ValueError("FL_ROUNDS must be between 1 and client_epochs")
    if AGGREGATION not in {"orthogonal", "scalar"}:
        raise ValueError("AGGREGATION must be orthogonal or scalar")
    if AGGREGATION == "scalar" and PEER_FRACTION is not None and not 0 <= PEER_FRACTION <= 1:
        raise ValueError("PEER_FRACTION must be None or in [0, 1]")
    if AGGREGATION == "orthogonal" and (
        not 0 <= GLOBAL_STEP <= 1 or not 0 < ORTHO_ENERGY <= 1 or not 0 < ORTHO_DECAY <= 1
        or min(ORTHO_MAX_RANK, ORTHO_ACTIVATIONS, ORTHO_IMAGES) < 1
        or ORTHO_BETA < 0 or ORTHO_TAU < 0
    ):
        raise ValueError("Invalid orthogonal aggregation settings")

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

    calibration = {}
    last_reset = dict.fromkeys(clients, 1)
    if AGGREGATION == "orthogonal":
        layers = orthogonal_layers(model, keys)
        if not layers:
            raise ValueError(f"No supported Linear or Conv2d weights match SHARE={SHARE!r}")

    output = Path(args.model_path)
    if AGGREGATION == "orthogonal":
        rule = "ortho_strict" if ORTHO_STRICT else "ortho_relaxed"
    else:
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
        if AGGREGATION == "orthogonal":
            states = aggregate_orthogonal(
                model, states, weights, layers, client_loaders, scheduler,
                calibration, last_reset, round_id,
            )
        else:
            states = aggregate_round(states, weights, keys, PEER_FRACTION)

    if AGGREGATION == "scalar" and SHARE == "all" and PEER_FRACTION is None:
        path = output / f"{args.method}.pth"
        torch.save(states[0], path)
        print(f"Saved global EMA weights to {path}")
    else:
        for k, state in states.items():
            torch.save(state, folder / f"client{k}.pth")
        print(f"Saved {len(states)} personalized EMA models in {folder}")


if __name__ == "__main__":
    main()
