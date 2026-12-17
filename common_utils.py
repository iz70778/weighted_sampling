import numpy as np
import torch
from diffusers import UNet2DModel, DDPMScheduler

from config import args


def get_diff_model(in_channels=None):
    if args.dataset == "cifar10":
        model = UNet2DModel(
            sample_size=32,
            in_channels=in_channels if in_channels else 3,
            out_channels=3,
            layers_per_block=2,
            block_out_channels=(128, 256, 256, 256),
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D", "DownBlock2D",),
            up_block_types=("UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D",),
            dropout=0.1,
            norm_num_groups=32,
            attention_head_dim=256,
            add_attention=True,
            resnet_time_scale_shift="default",
        ).to(args.device)
    elif args.dataset == "fmnist":
        model = UNet2DModel(
            sample_size=32,
            in_channels=in_channels if in_channels else 1,
            out_channels=1,
            layers_per_block=1,
            block_out_channels=(64, 128, 256),
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            dropout=0.0,
            norm_num_groups=32,
            norm_eps=1e-5,
            attention_head_dim=8,
            add_attention=True,
            resnet_time_scale_shift="default",
        ).to(args.device)
    elif args.dataset == "celeba":
        model = UNet2DModel(
            sample_size=64,
            in_channels=in_channels if in_channels else 3,
            out_channels=3,
            layers_per_block=2,
            block_out_channels=(128, 256, 256, 256, 512),
            down_block_types=(
                "DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D",
                "DownBlock2D",
            ),
            up_block_types=(
                "UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D",
                "UpBlock2D",
            ),
            dropout=0.1,
            norm_num_groups=32,
            norm_eps=1e-6,
            downsample_padding=0,
            attention_head_dim=None,  # One head at both 256 and 512 channels.
            add_attention=True,
            resnet_time_scale_shift="default",
        ).to(args.device)
    elif args.dataset == "tiny_imagenet":
        model = UNet2DModel(
            sample_size=64,
            in_channels=in_channels if in_channels else 3,
            out_channels=3,
            layers_per_block=2,
            block_out_channels=(128, 256, 256, 256),
            down_block_types=(
                "DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D",
            ),
            up_block_types=(
                "UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D",
            ),
            dropout=0.1,
            norm_num_groups=32,
            norm_eps=1e-5,
            downsample_padding=1,
            attention_head_dim=256,
            add_attention=True,
            resnet_time_scale_shift="default",
        ).to(args.device)
    else:
        raise NotImplementedError

    if args.method == "spire":
        model.class_embedding = torch.nn.Identity()
        model.register_to_config(class_embed_type="identity")

    return model


def get_train_scheduler():
    train_scheduler = DDPMScheduler(
        num_train_timesteps=args.T,
        beta_start=1e-4,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="epsilon",
        clip_sample=False
    )
    return train_scheduler


def get_weights(selected_clients, client_loaders):
    temp = np.array([len(client_loaders[client]) for client in selected_clients])
    return temp / temp.sum()


def mark_done(script, method):
    with args.done_file.open("a", encoding="utf-8") as f:
        f.write(f"{script}\t{method}\n")
