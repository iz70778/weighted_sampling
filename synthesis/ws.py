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
        temp = args.model_path / "fed_distill_all_peer0.25" / "pre_aggregation"
        temp = args.model_path / "fed_go_all_ortho_relaxed" / "pre_aggregation"

        model = load_trained_model(f"client{client}", model_path=temp)
        # model = load_trained_model(f"client{client_os}")
        num_samplings = int(weights[client] * args.num_samplings)
        print(f"Generating {num_samplings} images for Client {client}...")
        img_path = args.img_path / str(client)
        img_path.mkdir(parents=True, exist_ok=True)
        sample_data(model, img_path, num_samplings)
