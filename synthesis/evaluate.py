import csv
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch_fidelity import FeatureExtractorInceptionV3, FeatureExtractorVGG16
from torch_fidelity.datasets import ImagesPathDataset
from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
from torch_fidelity.metric_isc import isc_features_to_metric
from torch_fidelity.utils import cache_lookup_one_recompute_on_miss
from torchvision import transforms, datasets
from torchvision.datasets.folder import IMG_EXTENSIONS
from tqdm import tqdm

from config import args


@torch.inference_mode()
def evaluate_generated(metrics):
    size = args.image_size
    batch_size = args.test_batchsize
    device = args.device
    cache_key = f"{args.dataset}-train"
    cache_options = dict(cache=True, cache_root=Path(args.results_path / ".cache"), verbose=True)

    resize = transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR)
    to_tensor = transforms.PILToTensor()
    folder_transform = transforms.Compose([resize, to_tensor])
    train_transform = transforms.Compose([lambda image: image.convert("RGB"), resize, to_tensor])

    def folder_images(root):
        paths = sorted(
            path for path in Path(root).expanduser().rglob("*")
            if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS
        )
        return ImagesPathDataset(paths, transforms=folder_transform)

    real = None

    fake = folder_images(args.img_path)

    result = {}

    layers = []
    if "fid" in metrics:
        layers.append("2048")
    if "is" in metrics:
        layers.append("logits_unbiased")

    def training_images():
        nonlocal real
        if real is None:
            if args.dataset == "tiny_imagenet":
                raise NotImplementedError
                real = folder_images(args.dataset_path / "tiny-imagenet-200" / "train")
            elif args.dataset == "celeba":
                real = datasets.CelebA(args.dataset_path, split="train", transform=train_transform)
            elif args.dataset == "cifar10":
                real = datasets.CIFAR10(args.dataset_path, train=True, transform=train_transform)
            elif args.dataset == "fmnist":
                real = datasets.FashionMNIST(args.dataset_path, train=True, transform=train_transform)
            else:
                raise NotImplementedError
        return real

    def features(images, model, label, show_tqdm=False):
        batches = []
        loader = DataLoader(images, batch_size=batch_size)
        for batch in tqdm(loader, desc=label, leave=False, disable=not show_tqdm):
            pixels = batch if isinstance(batch, torch.Tensor) else batch[0]
            outputs = model(pixels.to(device))
            batches.append(tuple(output.cpu() for output in outputs))
        return tuple(torch.cat(layer) for layer in zip(*batches))

    if layers:
        inception = FeatureExtractorInceptionV3("inception-v3-compat", layers).to(device)
        generated = dict(zip(layers, features(fake, inception, "Generated Inception features")))
        if "fid" in metrics:
            real_stats = cache_lookup_one_recompute_on_miss(
                f"{cache_key}-fid-inception-2048",
                lambda: fid_features_to_statistics(
                    features(training_images(), inception, "Train Inception features", show_tqdm=True)[0]
                ),
                **cache_options,
            )
            fake_stats = fid_features_to_statistics(generated["2048"])
            score = fid_statistics_to_metric(fake_stats, real_stats, verbose=False)
            result["fid"] = score["frechet_inception_distance"]
        if "is" in metrics:
            score = isc_features_to_metric(generated["logits_unbiased"], splits=10)
            result["is"] = score["inception_score_mean"]
            result["is_std"] = score["inception_score_std"]
        del inception, generated

    if "recall" in metrics:
        vgg = FeatureExtractorVGG16("vgg16", ["fc2_relu"]).to(device)
        generated = features(fake, vgg, "Generated VGG features")[0].to(device)
        reference = cache_lookup_one_recompute_on_miss(
            f"{cache_key}-recall-vgg16-fc2_relu",
            lambda: features(training_images(), vgg, "Train VGG features", show_tqdm=True)[0],
            **cache_options,
        )
        del vgg

        radii = []
        chunk_size = 512
        for block, queries in enumerate(generated.split(chunk_size)):
            distances = torch.cdist(queries, generated)
            start = block * chunk_size
            distances[:, start:start + len(queries)].fill_diagonal_(torch.inf)
            radii.append(distances.topk(3, largest=False).values[:, -1])
        radii = torch.cat(radii)
        covered = torch.zeros((), dtype=torch.long, device=device)
        for queries in reference.split(batch_size):
            covered += (torch.cdist(queries.to(device), generated) <= radii).any(dim=1).sum()
        result["recall"] = covered.item() / len(reference)

    return result


if __name__ == '__main__':
    result = evaluate_generated("fid")

    for k, v in result.items():
        result[k] = round(v, 2)
        print(f"{k}: {result[k]}")

    log_path = args.results_path / "fid.csv"
    now = datetime.now().strftime("%m-%d %H:%M")

    with log_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            now,
            args.dataset,
            args.method,
            result.get("fid", ""),
            result.get("is", ""),
            result.get("recall", ""),
            "",  # 备注
        ])