import os
import torch
from PIL import ImageFilter
from torch.utils.data import DataLoader, Subset
from torchvision.transforms.functional import to_pil_image
from diffusers import DDPMScheduler

from config import args
from data.fetch import fetch_dataset_tiny_imagenet


def get_cl_train_dataloader(wnid=None):
    train_data, test_data = fetch_dataset_tiny_imagenet(args=args)

    if wnid is not None:
        class_id = train_data.class_to_idx[wnid]
        indices = [
            i for i, label in enumerate(train_data.targets)
            if label == class_id
        ]

        train_data = Subset(train_data, indices)

        print(f"Selected class: {wnid}, samples: {len(indices)}")

    train_loader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True,
    )

    return train_loader

@torch.no_grad()
def save_noisy_image(timesteps, save_dir, radius=1.5):
    torch.seed()
    train_loader = get_cl_train_dataloader(wnid="n01443537")

    # 随机抽取一张图片
    images = next(iter(train_loader))[0]
    x_0 = images[:1]

    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        beta_schedule="linear",
    )

    noise = torch.randn_like(x_0)
    os.makedirs(save_dir, exist_ok=True)

    # 保存原始图片
    original = to_pil_image(
        ((x_0[0] + 1) / 2).clamp(0, 1).cpu()
    )
    original.save(os.path.join(save_dir, "original.png"))

    for timestep in timesteps:
        # DDPM 加噪
        t = torch.tensor([timestep], device=x_0.device)
        x_t = scheduler.add_noise(x_0, noise, t)

        # 转换为 PIL 图片
        image = to_pil_image(
            ((x_t[0] + 1) / 2).clamp(0, 1).cpu()
        )

        # 高斯模糊
        image = image.filter(
            ImageFilter.GaussianBlur(radius=radius)
        )

        image.save(
            os.path.join(save_dir, f"noisy_{timestep}.png")
        )


if __name__ == "__main__":

    # save_noisy_image(
    #     timesteps=[299, 300, 400, 999],
    #     save_dir="imgs/1",
    #     radius=1.5,
    # )

    save_noisy_image(
        timesteps=[99,100, 400, 999],
        save_dir="imgs/2",
        radius=1.5,
    )

    save_noisy_image(
        timesteps=[49, 50, 400, 999],
        save_dir="imgs/3",
        radius=1.5,
    )

    # save_noisy_image(
    #     timesteps=[9, 10, 400, 999],
    #     save_dir="imgs/4",
    #     radius=1.5,
    # )