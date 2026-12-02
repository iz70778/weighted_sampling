from config import args
from synthesis.syn_utils import load_trained_model, sample_data

if __name__ == "__main__":
    model = load_trained_model(args.method)
    sample_data(model, args.img_path, args.num_samplings)

