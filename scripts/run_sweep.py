from scripts.script_utils import train_sweep

if __name__ == "__main__":
    server = "dss"
    max_jobs = 1
    script_methods = [
        *[("train.os", f"client{i}_os") for i in range(5)],
        # ("train.os", "cl"),
        # ("train.fed_diffuse", "fed_diffuse"),
        # ("train.vq", "codebooks"),
        # ("train.pfdm", "pfdm"),
        # ("train.vq", "vq"),
    ]

    dataset = [
        # "cifar10",
        # "fmnist",
        "celeba",
        # "tiny_imagenet",
    ][0]

    grid = {
        "device": ["cuda:1"],
        "seed": [0],
    }

    train_sweep(script_methods, server, dataset, max_jobs, grid)

# bash scripts/run.sh --server dss --script train.os --method cl --log
# --dataset celeba --device cuda:1

# python -m scripts.run --script train.sweep