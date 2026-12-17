from pathlib import Path

from synthesis.syn_utils import load_trained_model
import torch
from diffusers import DDIMScheduler
from torchvision.utils import save_image
from tqdm import tqdm

from common_utils import get_train_scheduler
from config import args


@torch.inference_mode()
def _sample(model, img_path, num_samplings, embedding, scheduler, show_tqdm, **step_kwargs):
    img_path.mkdir(parents=True, exist_ok=True)
    model.eval()

    for i in tqdm(range(0, num_samplings, args.test_batchsize), disable=not show_tqdm):
        n = min(args.test_batchsize, num_samplings - i)
        x = torch.randn(n, args.image_channel, args.image_size, args.image_size, device=args.device)

        condition = embedding.expand(n, -1)
        for t in scheduler.timesteps:
            noise_pred = model(x, t, class_labels=condition).sample
            x = scheduler.step(noise_pred, t, x, **step_kwargs).prev_sample

        x = (x.clamp(-1, 1) + 1) / 2
        for j, img in enumerate(x):
            save_image(img, img_path / f"{i + j:05d}.png")


def ddpm_sample(model, img_path, num_samplings, embedding, show_tqdm=False):
    scheduler = get_train_scheduler()
    _sample(model, img_path, num_samplings, embedding, scheduler, show_tqdm)


def ddim_sample(model, img_path, num_samplings, embedding,
                num_inference_steps=50, eta=0.0, show_tqdm=False):
    scheduler = DDIMScheduler.from_config(get_train_scheduler().config)
    scheduler.set_timesteps(num_inference_steps)
    _sample(model, img_path, num_samplings, embedding, scheduler, show_tqdm, eta=eta)


def sample_data(model, img_path, num_samplings, embedding):
    if args.ddim:
        ddim_sample(model, img_path, num_samplings, embedding)
    else:
        ddpm_sample(model, img_path, num_samplings, embedding)


if __name__ == "__main__":
    clients = list(range(args.num_clients))
    weights = [1 / args.num_clients for _ in range(args.num_clients)]

    model = load_trained_model("spire")
    for client in range(args.num_clients):
        embedding = torch.load(args.check_path / "embeddings" / f"client{client}.pt", map_location=args.device,
                               weights_only=True)
        num_samplings = int(weights[client] * args.num_samplings)
        print(f"Generating {num_samplings} images for Client {client}...")
        sample_data(model, args.img_path / str(client), num_samplings, embedding)
