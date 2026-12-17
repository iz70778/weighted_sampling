from pathlib import Path

from common_utils import get_weights
from config import args
from data.data_loder import get_fl_train_dataloader
from synthesis.syn_utils import load_trained_model, sample_data

if __name__ == "__main__":

    clients = list(range(args.num_clients))
    client_loaders = get_fl_train_dataloader()

    if args.method == "ws":
        weights = get_weights(clients, client_loaders)
    else:
        weights = [1 / args.num_clients for _ in range(args.num_clients)]

    for client in clients:
        # temp = args.model_path / "fed_distill_decoder_peer0.5" /  "pre_aggregation"
        # temp = args.model_path / "fed_distill_decoder_avg" / "pre_aggregation"
        # temp = args.model_path / "fed_distill_all_peer0.25" / "pre_aggregation"
        # temp = args.model_path / "fed_go_all_ortho_relaxed" / "pre_aggregation"
        # temp = args.model_path / "fed_go_encoder_ortho_time_stratified_1_images512" / "pre_aggregation"
        # temp = args.model_path / "fed_go_mid_plus_neighbors_ortho_time_stratified_1_images512" / "pre_aggregation"
        # temp = args.model_path / "fed_go_mid_plus_neighbors_images1024" / "5" / "pre_aggregation"
        # temp = args.model_path / "fed_go_mid_plus_neighbors_images1024" / "2" / "after_aggregation"
        # temp = args.model_path / "fed_go_mid_plus_neighbors_images1024"
        # temp = "results/cifar10/checkpoints/fed_go_global_step5_midneighbor/5/pre_aggregation"
        # temp = "results/celeba/checkpoints/fed_go/5/pre_aggregation"
        # temp = "results/cifar10/checkpoints/fed_go/5/pre_aggregation"
        temp = "results/cifar10/models/fed_go_mid_images1024"
        # temp = "results/celeba/checkpoints/fed_go/5/after_aggregation"
        # temp = "results/fmnist/checkpoints/fed_go/2/pre_aggregation"


        # temp = args.model_path
        # temp = args.model_path / "50"

        temp = Path(temp)
        # model = load_trained_model(f"client{client}_os_50", model_path=temp)
        model = load_trained_model(f"client{client}", model_path=temp)
        # model = load_trained_model(f"client{client}", model_path=temp)
        # model = load_trained_model(f"client{client}_os")
        num_samplings = int(weights[client] * args.num_samplings)
        print(f"Generating {num_samplings} images for Client {client}...")
        img_path = args.img_path / str(client)
        img_path.mkdir(parents=True, exist_ok=True)
        sample_data(model, img_path, num_samplings)
