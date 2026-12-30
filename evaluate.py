"""Recompute the accuracy of a trained checkpoint and compare it with its record.log.

    python evaluate.py ../Results/<folder>/2024_08_20__16_51_02

By default only the sampled nodes are counted, averaged over batches, exactly as
during training. --all_nodes counts every node; that is a different metric and
must not be compared with record.log. See GLOSSARY.md.
"""
import json
import re
import sys
from argparse import ArgumentParser
from pathlib import Path


# record.log: "Epo: 253, ..., t_Acc: 0.9239, ..., t_Peak_Acc: 0.9794, ..."
LOG_PREFIX = {"valid": "V", "test": "t"}
TOLERANCE = 1e-4  # record.log keeps 4 decimals


def read_recorded_accuracy(log_path, subset):
    """Return (epoch, overall, peak) of the epoch whose weights are in model_Best.pt."""
    best, current = None, None
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "Epo: " in line:
                current = line
            elif "Trained model saved" in line:
                best = current
    if best is None:
        return None
    prefix = LOG_PREFIX[subset]
    overall = re.search(rf", {prefix}_Acc: (-?[\d.]+)", best)
    peak = re.search(rf", {prefix}_Peak_Acc: (-?[\d.]+)", best)
    return int(re.search(r"Epo: (\d+)", best)[1]), float(overall[1]), float(peak[1])


def agrees(computed, recorded):
    return abs(round(computed, 4) - recorded) <= TOLERANCE + 1e-9


def parse_args():
    parser = ArgumentParser(description="Recompute the accuracy of a trained checkpoint.")
    parser.add_argument("ckpt_dir", type=Path, help="checkpoint folder, e.g. ../Results/<folder>/2024_08_20__16_51_02")
    parser.add_argument("--data_root", type=Path, default="../Data", help="folder that contains the datasets")
    parser.add_argument("--subset", choices=("valid", "test"), default="test")
    parser.add_argument("--all_nodes", action="store_true", help="count every node instead of the sampled nodes")
    return parser.parse_args()


def load_structures(ckpt_dir, subset, all_nodes):
    """Return ['<dataset>/<structure>', ...] and their sampled nodes (None if not recorded)."""
    from Utils import split

    if all_nodes and not (ckpt_dir / split.SPLIT_FILE).exists():
        with open(ckpt_dir / "data_paths.json") as f:
            return [split.structure_key(p) for p in json.load(f)[subset]], None
    try:
        record = split.load_split(ckpt_dir)[subset]
    except split.SplitError as e:
        raise split.SplitError(f"{e}\nThe recorded accuracy cannot be recomputed. Use --all_nodes to count every node instead.")
    return list(record), list(record.values())


def main(args):
    import torch
    from torch_geometric.loader import DataLoader
    from Models.LSTM import GraphLSTM
    from Utils import accuracy, dataset, normalization, split, utils

    with open(args.ckpt_dir / "training_args.json") as f:
        train_args = json.load(f)
    with open(args.ckpt_dir / "norm_dict.json") as f:
        norm_dict = json.load(f)
    neglect_beam = train_args["neglect_beam_My_Sz"]

    structures, sampled_indexes = load_structures(args.ckpt_dir, args.subset, args.all_nodes)
    split.check_structures(structures, args.data_root)
    graphs = dataset.GroundMotionDataset(folder=train_args["dataset_name"], graph_type=train_args["whatAsNode"],
                                         timesteps=train_args["timesteps"], data_root=args.data_root, structures=structures)
    if sampled_indexes is None:
        sampled_indexes = [()] * len(structures)  # not used with --all_nodes
    graphs, _ = normalization.normalize_dataset(graphs, norm_dict, sampled_indexes=sampled_indexes)
    loader = DataLoader(graphs, batch_size=train_args["batch_size"], shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    y_start, y_finish, target_dict = utils.get_target_index(train_args["target"], neglect_beam)
    model_args = {name: train_args[name] for name in (
        "gnn_num_layers", "gnn_hidden_dim", "head_num", "latent_dim", "graph_lstm_hidden_dim",
        "graph_lstm_num_layers", "node_lstm_hidden_dim", "node_lstm_num_layers")}
    model = GraphLSTM(node_dim=graphs[0].x.shape[1], edge_dim=graphs[0].edge_attr.shape[1],
                      ground_motion_dim=graphs[0].ground_motions.shape[-1], output_dim=y_finish - y_start,
                      device=device, **model_args).to(device)
    model.load_state_dict(torch.load(args.ckpt_dir / "Models" / "model_Best.pt", map_location=device))
    model.eval()

    # same columns as the loss and accuracy in train.py
    columns = [i for i in range(y_finish - y_start) if not (neglect_beam and i in (6, 7, 10, 11, 24, 25, 28, 29))]
    groups = {"all": columns, **{name: list(range(i - y_start, j - y_start)) for name, (i, j) in target_dict.items()}}
    total = {name: [0.0, 0.0] for name in groups}
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output, keeped_indexes = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.ptr,
                                           batch.sampled_index, batch.ground_motions, sample_node=not args.all_nodes)
            y = batch.y[keeped_indexes]
            for name, index in groups.items():
                total[name][0] += accuracy.R2_score(output[:, :, index], y[:, :, index]).item()
                total[name][1] += accuracy.peak_R2_score(output[:, :, index], y[:, :, index]).item()
    result = {name: (overall / len(loader), peak / len(loader)) for name, (overall, peak) in total.items()}

    print(f"\n{args.ckpt_dir.name}, {args.subset}: {len(graphs)} structures, "
          f"{'ALL nodes' if args.all_nodes else 'sampled nodes'}")
    print(f"{'':10}{'overall':>10}{'peak':>10}")
    for name, (overall, peak) in result.items():
        print(f"{name:10}{overall:10.4f}{peak:10.4f}")

    if args.all_nodes:
        print("\nAll-node accuracy: do not compare with record.log, which counts sampled nodes only.")
        return True
    log_path = args.ckpt_dir / "record.log"
    recorded = read_recorded_accuracy(log_path, args.subset) if log_path.exists() else None
    if recorded is None:
        print("\nNo record to compare with (record.log is missing or has no saved epoch).")
        return True
    epoch, overall, peak = recorded
    match = agrees(result["all"][0], overall) and agrees(result["all"][1], peak)
    print(f"{'record.log':10}{overall:10.4f}{peak:10.4f}   (epoch {epoch})")
    print("\nMATCH: same as the recorded accuracy." if match else "\nMISMATCH: differs from the recorded accuracy.")
    return match


if __name__ == "__main__":
    from Utils.split import SplitError
    try:
        sys.exit(0 if main(parse_args()) else 1)
    except SplitError as e:
        sys.exit(f"Error: {e}")
