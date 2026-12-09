import re
from pathlib import Path

import torch
from diffusers import DDIMScheduler, EMAModel, UNet2DModel
from torchvision.utils import save_image
from tqdm import tqdm

from common_utils import get_train_scheduler, get_diff_model
from config import args

def ddim_jump(model, scheduler, x_t, t: int, s: int):
    alpha_t = scheduler.alphas_cumprod[t].to(x_t.device)

    noise_pred = model(x_t, t).sample
    x0_pred = (x_t - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()

    if s == -1:
        return x0_pred

    alpha_s = scheduler.alphas_cumprod[s].to(x_t.device)

    return alpha_s.sqrt() * x0_pred + (1 - alpha_s).sqrt() * noise_pred

def ddpm_sample(model, img_path, num_samplings=args.num_samplings, show_tqdm=False):
    train_scheduler = get_train_scheduler()
    model.eval()
    with torch.no_grad():
        for i in tqdm(
                range(0, num_samplings, args.test_batchsize),
                disable=not show_tqdm
        ):
            n = min(args.test_batchsize, num_samplings - i)
            x = torch.randn(n, args.image_channel, args.image_size, args.image_size, device=args.device)
            for t in train_scheduler.timesteps:
                noise_pred = model(x, t).sample
                x = train_scheduler.step(noise_pred, t, x).prev_sample
            x = (x.clamp(-1, 1) + 1) / 2
            for j, img in enumerate(x):
                save_image(img, img_path / f"{i + j:05d}.png")


def ddim_sample(model, img_path, num_samplings=args.num_samplings,
                num_inference_steps=50, eta=0.0, show_tqdm=False,
                ):
    train_scheduler = get_train_scheduler()
    sample_scheduler = DDIMScheduler.from_config(train_scheduler.config)
    sample_scheduler.set_timesteps(num_inference_steps)
    model.eval()
    with torch.no_grad():
        for i in tqdm(
                range(0, num_samplings, args.test_batchsize),
                disable=not show_tqdm
        ):
            n = min(args.test_batchsize, num_samplings - i)
            x = torch.randn(n, args.image_channel, args.image_size, args.image_size, device=args.device)
            for t in sample_scheduler.timesteps:
                noise_pred = model(x, t).sample
                x = sample_scheduler.step(noise_pred, t, x, eta=eta).prev_sample
            x = (x.clamp(-1, 1) + 1) / 2
            for j, img in enumerate(x):
                save_image(img, img_path / f"{i + j:05d}.png")


def sample_data(model, img_path, num_samplings, show_tqdm=True):
    if args.ddim:
        ddim_sample(model, img_path, num_samplings, show_tqdm=show_tqdm)
    else:
        ddpm_sample(model, img_path, num_samplings, show_tqdm=show_tqdm)


def load_ema_checkpoint(model, checkpoint):
    model.load_state_dict(checkpoint["model"])

    ema_model = EMAModel(model.parameters())
    ema_model.load_state_dict(checkpoint["ema"])
    ema_model.copy_to(model.parameters())


def load_trained_model(model_name, model_path=args.model_path):
    print(f"load: {model_path / model_name}")
    checkpoint = torch.load(
        model_path / f"{model_name}.pth",
        map_location=args.device,
        weights_only=True,
    )

    if "model_config" in checkpoint:
        model = UNet2DModel.from_config(checkpoint["model_config"]).to(args.device)
    else:
        model = get_diff_model()

    if "ema" in checkpoint:
        load_ema_checkpoint(model, checkpoint)
    elif "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint)

    return model


def mv_checkpoints_to_model(name_pattern, epoch, in_channels=3):
    src = args.check_path
    dst = args.model_path
    pattern = re.compile(rf"({name_pattern})_{epoch}\.pth")
    model = get_diff_model(in_channels).cpu()
    for src in Path(src).rglob(f"*_{epoch}.pth"):
        match = pattern.fullmatch(src.name)
        if match and src.is_file():
            target = dst / f"{match[1]}.pth"
            checkpoint = torch.load(src, map_location="cpu", weights_only=True)
            load_ema_checkpoint(model, checkpoint)
            torch.save(model.state_dict(), target)
            print(f"cp {src} {target}")
