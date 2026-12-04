import io
import os
from dataclasses import dataclass

import numpy as np
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from common_utils import get_train_scheduler
from config import args
from synthesis.syn_utils import load_trained_model


@dataclass
class Parameters:
    tensors: list[bytes]
    tensor_type: str = "numpy.ndarray"


def ndarrays_to_parameters(ndarrays):
    tensors = []
    for array in ndarrays:
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        tensors.append(buffer.getvalue())
    return Parameters(tensors=tensors)


def parameters_to_ndarrays(parameters):
    return [
        np.load(io.BytesIO(tensor), allow_pickle=False)
        for tensor in parameters.tensors
    ]


def get_step_size(alpha_bar_t, rho, p):
    # assert (p >= 1.0) and (rho <= 0.5)
    return rho * (1 - alpha_bar_t) ** p  # / (3 * 2**p)


def get_mixture_scores(coef_comp, grad_comp):
    k, n, c, h, w = grad_comp.shape
    return coef_comp.view(k, n, 1).mul(grad_comp.view(k, n, -1)).sum(0).view(n, c, h, w)


def ula_step(x, neg_gradlogp, eta):
    std = (2 * eta) ** 0.5
    x = x - neg_gradlogp.mul(eta) + torch.randn_like(neg_gradlogp).mul(std)
    return x


def aggregate_fit(x, t, noises, train_scheduler):
    alpha_bar_t = train_scheduler.alphas_cumprod[t].item()

    # rho = 0.1
    # ord = 0.5

    rho = 0.1
    ord = 1

    # rho = 1
    # ord = 2

    # Standard DDPM score
    # alpha_t = train_scheduler.alphas[t].item()
    # epsilon = noises[0]
    # score = -epsilon / (1 - alpha_bar_t) ** 0.5
    # noise = torch.randn_like(x)
    # snr = 0.27
    # grad_norm = score.flatten(1).norm(dim=1).mean()
    # noise_norm = noise.flatten(1).norm(dim=1).mean()
    # eta_t = 2 * alpha_t * (
    #         snr * noise_norm / grad_norm.clamp_min(1e-8)
    # ) ** 2


    eta_t = get_step_size(alpha_bar_t, rho, ord)
    # mixed samplings
    epsilons = torch.stack(noises, dim=0)
    mix_grads = epsilons * 1 / (1 - alpha_bar_t) ** 0.5
    mix_energies = epsilons.norm(p=2, dim=(2, 3, 4)).pow(2)
    logits = -mix_energies
    mix_coefs = logits.softmax(dim=0)
    mixture_scores = get_mixture_scores(mix_coefs, mix_grads)
    x = ula_step(x, mixture_scores, eta_t)

    return x

def aggregate_fit_sde(x, t, noises, train_scheduler):
    alpha_bar_t = train_scheduler.alphas_cumprod[t].item()
    alpha_t = train_scheduler.alphas[t].item()

    # Standard DDPM score
    epsilon = noises[0]
    score = -epsilon / (1 - alpha_bar_t) ** 0.5

    # Gaussian noise
    noise = torch.randn_like(x)

    # Adaptive step size
    snr = 0.27

    grad_norm = score.flatten(1).norm(dim=1).mean()
    noise_norm = noise.flatten(1).norm(dim=1).mean()

    eta_t = 2 * alpha_t * (
            snr * noise_norm / grad_norm.clamp_min(1e-8)
    ) ** 2

    # Langevin update
    x = x + eta_t * score + (2 * eta_t) ** 0.5 * noise

    return x


if __name__ == "__main__":
    img_path = args.img_path / args.method
    os.makedirs(img_path, exist_ok=True)

    client_models = []

    train_scheduler = get_train_scheduler()

    # train_scheduler.set_timesteps(args.T)
    train_scheduler.set_timesteps(50)
    timesteps = train_scheduler.timesteps.tolist()
    next_timesteps = timesteps[1:] + [-1]

    num_clients = args.num_clients
    num_clients = 5
    for client in range(num_clients):
        model = load_trained_model(f"client{client}_os")
        model.eval()
        client_models.append(model)
    with torch.no_grad():
        for start in tqdm(range(0, args.num_samplings, args.test_batchsize), desc="Generating"):
            current_batch_size = min(args.test_batchsize, args.num_samplings - start)

            x = torch.randn(
                current_batch_size, args.image_channel, args.image_size, args.image_size, device=args.device
            )

            # for t in train_scheduler.timesteps:
            #     noises = []
            #     for model in client_models:
            #         noise_pred = model(x, t).sample
            #         noises.append(noise_pred)
            #
            #     x = aggregate_fit(x, t, noises, train_scheduler)

            for t, next_t in zip(timesteps, next_timesteps):
                # 所有客户端在同一个 x 和 t 上预测噪声
                noises = []
                for model in client_models:
                    noises.append(model(x, t).sample)

                epsilons = torch.stack(noises, dim=0)
                mix_energies = epsilons.norm(p=2, dim=(2, 3, 4)).pow(2)
                logits = -mix_energies
                mix_coefs = logits.softmax(dim=0)
                epsilon = get_mixture_scores(mix_coefs, epsilons)

                # 用融合后的预测噪声做一次 DDIM 更新
                alpha_bar_t = train_scheduler.alphas_cumprod[t].item()
                x0_pred = (x - (1 - alpha_bar_t) ** 0.5 * epsilon) / alpha_bar_t ** 0.5

                if next_t == -1:
                    x = x0_pred
                    break

                alpha_bar_next = train_scheduler.alphas_cumprod[next_t].item()
                x = alpha_bar_next ** 0.5 * x0_pred + (1 - alpha_bar_next) ** 0.5 * epsilon

                # 在跳步后的 x 上重新收集所有客户端的预测，再做一次校正
                noises_next = []
                for model in client_models:
                    noises_next.append(model(x, next_t).sample)

                x = aggregate_fit(x, next_t, noises_next, train_scheduler)

            x = (x.clamp(-1, 1) + 1) / 2

            for j, img in enumerate(x):
                save_image(img, img_path / f"{start + j:05d}.png")
