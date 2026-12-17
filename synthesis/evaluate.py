"""在项目根目录运行，args.img_path 指向方法目录（例如 results/cifar10/imgs/ws）。

python evaluate_client_fid.py                 # 逐个客户端计算两项 FID
python evaluate_client_fid.py --client-id 0   # 只评估客户端 0
python evaluate_client_fid.py --combined      # 原来的合并 FID
其余项目参数仍由 config.py 解析。
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torch_fidelity import FeatureExtractorInceptionV3, FeatureExtractorVGG16
from torch_fidelity.datasets import ImagesPathDataset
from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
from torch_fidelity.metric_isc import isc_features_to_metric
from torch_fidelity.utils import cache_lookup_one_recompute_on_miss
from torchvision import datasets, transforms
from torchvision.datasets.folder import IMG_EXTENSIONS
from tqdm import tqdm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--client-id", type=int)
    options, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining

from config import args


def _resize():
    size = args.image_size
    return transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR)


def _folder_images(root):
    paths = sorted(
        p for p in Path(root).expanduser().rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
    )
    # ImagesPathDataset 读取时会转成 RGB，生成图无需再次做 CelebA 的中心裁剪。
    transform = transforms.Compose([_resize(), transforms.PILToTensor()])
    return ImagesPathDataset(paths, transforms=transform)


def _training_images():
    transform = transforms.Compose([
        transforms.Lambda(lambda image: image.convert("RGB")),
        *([transforms.CenterCrop(178)] if args.dataset == "celeba" else []),
        _resize(),
        transforms.PILToTensor(),
    ])
    root = Path(args.dataset_path).expanduser()
    if args.dataset == "tiny_imagenet":
        return datasets.ImageFolder(root / "train", transform=transform)
    if args.dataset == "celeba":
        return datasets.CelebA(root, split="train", transform=transform)
    if args.dataset == "cifar10":
        return datasets.CIFAR10(root, train=True, transform=transform)
    if args.dataset == "fmnist":
        return datasets.FashionMNIST(root, train=True, transform=transform)
    raise NotImplementedError(args.dataset)


def _features(images, model, label):
    loader = DataLoader(images, batch_size=args.test_batchsize, shuffle=False, drop_last=False)
    batches = []
    for batch in tqdm(loader, desc=label, leave=False):
        pixels = batch if isinstance(batch, torch.Tensor) else batch[0]
        outputs = model(pixels.to(args.device))
        batches.append(tuple(output.cpu() for output in outputs))
    return tuple(torch.cat(layer) for layer in zip(*batches))


def _cached_real(name, compute):
    return cache_lookup_one_recompute_on_miss(
        f"{args.dataset}-train-{name}", compute,
        cache=True, cache_root=Path(args.results_path) / ".cache", verbose=True,
    )


def _fid(fake_stats, real_stats):
    score = fid_statistics_to_metric(fake_stats, real_stats, verbose=False)
    return score["frechet_inception_distance"]


def _load_partition(n_train):
    path = Path(args.results_path) / "indices.json"
    with path.open(encoding="utf-8") as f:
        partition = json.load(f)
    seen = set()
    for k, indices in enumerate(partition):
        for i in indices:
            seen.add(i)
    return partition


@torch.inference_mode()
def evaluate_client_fid(client_id=None):
    train = _training_images()
    partition = _load_partition(len(train))

    client_ids = range(len(partition)) if client_id is None else [client_id]
    clients = {}
    for k in client_ids:
        folder = args.img_path / str(k)
        fake = _folder_images(folder)
        clients[k] = fake

    inception = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(args.device).eval()
    train_features = None

    def global_stats():
        nonlocal train_features
        train_features = _features(train, inception, "Train Inception features")[0]
        return fid_features_to_statistics(train_features)

    def local_stats(indices):
        features = _features(Subset(train, indices), inception, "Local Inception features")[0]
        return fid_features_to_statistics(features)

    real_global = _cached_real("fid-inception-2048", global_stats)
    results = {}
    for k, fake in clients.items():
        indices = partition[k]
        fake_stats = fid_features_to_statistics(
            _features(fake, inception, f"Client {k} generated features")[0]
        )
        fid_global = round(_fid(fake_stats, real_global), 2)
        real_local = _cached_real(
            f"fid-inception-2048-client{k}",
            lambda idx=indices: local_stats(idx),
        )
        fid_local = round(_fid(fake_stats, real_local), 2)
        results[k] = dict(
            # n_fake=len(fake), n_global=len(train), n_local=len(indices),
            fid_global=fid_global, fid_local=fid_local,
        )
        print(f"Client {k} | FID_global={fid_global:.2f} | FID_local={fid_local: .2f}", flush=True)
    return results


@torch.inference_mode()
def evaluate_generated(metrics="fid"):
    fake = _folder_images(args.img_path)
    result = {}
    layers = []
    if "fid" in metrics:
        layers.append("2048")
    if "is" in metrics:
        layers.append("logits_unbiased")

    if layers:
        inception = FeatureExtractorInceptionV3("inception-v3-compat", layers).to(args.device).eval()
        generated = dict(zip(layers, _features(fake, inception, "Generated Inception features")))
        if "fid" in metrics:
            real_stats = _cached_real(
                "fid-inception-2048",
                lambda: fid_features_to_statistics(
                    _features(_training_images(), inception, "Train Inception features")[0]
                ),
            )
            result["fid"] = _fid(fid_features_to_statistics(generated["2048"]), real_stats)
        if "is" in metrics:
            score = isc_features_to_metric(generated["logits_unbiased"], splits=10)
            result["is"] = score["inception_score_mean"]
            result["is_std"] = score["inception_score_std"]
        del inception, generated

    if "recall" in metrics:
        vgg = FeatureExtractorVGG16("vgg16", ["fc2_relu"]).to(args.device).eval()
        generated = _features(fake, vgg, "Generated VGG features")[0].to(args.device)
        reference = _cached_real(
            "recall-vgg16-fc2_relu",
            lambda: _features(_training_images(), vgg, "Train VGG features")[0],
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
        covered = torch.zeros((), dtype=torch.long, device=args.device)
        for queries in reference.split(args.test_batchsize):
            covered += (torch.cdist(queries.to(args.device), generated) <= radii).any(dim=1).sum()
        result["recall"] = covered.item() / len(reference)
    return result


def main(client_id=None):
    now = datetime.now().strftime("%m-%d %H:%M")
    root = Path(args.results_path)
    if args.pfl is False:
        result = evaluate_generated("fid")
        for key, value in result.items():
            result[key] = round(value, 2)
            print(f"{key}: {result[key]}")
        with (root / "fid.csv").open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                now, args.dataset, args.method, result.get("fid", ""),
                result.get("is", ""), result.get("recall", ""), "",
            ])
    else:
        results = evaluate_client_fid(client_id)
        log_path = root / "fid_clients.csv"
        with log_path.open("a", newline="", encoding="utf-8") as f:
            columns = ["time", "dataset", "method", "client_id", "fid_global", "fid_local"]
            writer = csv.DictWriter(f, fieldnames=columns)
            if f.tell() == 0:
                writer.writeheader()
            for k, row in results.items():
                writer.writerow(dict(time=now, dataset=args.dataset, method=args.method, client_id=k, **row))


if __name__ == "__main__":
    main(options.client_id)
