import math
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from common_utils import get_diff_model, get_train_scheduler, get_weights
from config import args
from data.data_loder import get_fl_train_dataloader

from train.train_utils import get_optimizer, get_warmup_steps, weight_aggregate


def new_embedding(model):
    dim = model.time_embedding.linear_2.out_features
    return torch.nn.Parameter(torch.randn(1, dim, device=args.device))


if __name__ == "__main__":
    clients = np.arange(args.num_clients)
    client_loaders = get_fl_train_dataloader()
    num_clients_per_round = math.ceil(len(clients) * args.client_selected_ratio)
    num_epochs_per_round = math.ceil(args.client_epochs / args.rounds)

    global_model = get_diff_model()
    train_scheduler = get_train_scheduler()
    embeddings = [new_embedding(global_model) for _ in clients]

    emb_dir = args.check_path / f"embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    for cur_round in tqdm(range(1, args.rounds + 1), dynamic_ncols=True):
        print(f"Start round {cur_round}-------------------")
        selected_clients = np.random.choice(clients, num_clients_per_round, replace=False)
        weights = get_weights(selected_clients, client_loaders)
        global_state = None
        for i, client in enumerate(selected_clients):
            local_model = get_diff_model()
            local_model.load_state_dict(global_model.state_dict())
            embedding = embeddings[client]
            optimizer = get_optimizer(local_model)
            optimizer.add_param_group({"params": [embedding], "lr": args.lr})
            client_loader = client_loaders[client]
            warmup_steps = get_warmup_steps(client_loader)
            avg_loss = 0
            for epoch in range(0, num_epochs_per_round):
                update_step = ((cur_round - 1) * num_epochs_per_round + epoch) * len(client_loader)
                total_loss = 0.0
                for x0, *_ in client_loaders[client]:
                    x0 = x0.to(args.device)
                    B = x0.shape[0]
                    t = torch.randint(0, args.T, (B,), device=args.device)
                    noise = torch.randn_like(x0)
                    xt = train_scheduler.add_noise(x0, noise, t)

                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.bf_16):
                        noise_pred = local_model(xt, t, class_labels=embedding.expand(B, -1)).sample
                    loss = F.mse_loss(noise_pred.float(), noise.float())
                    update_step += 1
                    lr = args.lr * min(update_step / warmup_steps, 1.0)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([*local_model.parameters(), embedding], max_norm=1.0)
                    optimizer.step()
                    total_loss += loss.item()
                avg_loss = total_loss / len(client_loader)
            print(f"Round{cur_round} - Rank {i} - Client {client} Loss = {avg_loss:.4f}")

            # Algorithm 1 第 9 行。等权平均所有参与客户端的 backbone，包括 mid_block。
            client_state = local_model.state_dict()
            global_state = weight_aggregate(global_state, client_state, weights[i])
            del local_model
            del optimizer

        global_model.load_state_dict(global_state)
        if cur_round % 20 == 0:
            torch.save(global_model.state_dict(), args.check_path / f"{args.method}_{cur_round}.pth")
            for client, embedding in enumerate(embeddings):
                torch.save(embedding.detach().cpu(), emb_dir / f"client{client}.pt")

    torch.save(global_model.state_dict(), args.model_path / f"{args.method}.pth")
    for client, embedding in enumerate(embeddings):
        torch.save(embedding.detach().cpu(), emb_dir / f"client{client}.pt")
