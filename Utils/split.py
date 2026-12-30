"""Read, check and write a data split.

A split records which group (train/valid/test) every structure belongs to, plus
the sampled nodes of every structure. See GLOSSARY.md.
"""
import json
import os
from collections import Counter
from pathlib import Path


SPLIT_FILE = "data_path_and_sample_index.json"
GROUPS = ("train", "valid", "test")
REQUIRED_FILES = ("structure_graph_NodeAsNode.pt", "ground_motion_1.txt", "ground_motion_2.txt")

DEFAULT_DATASET = "Nonlinear_Dynamic_Analysis_WorldGM_TaiwanAdjustedMoreSection_MoreYFeature_MCE_0001-2000"
DEFAULT_OTHER_DATASETS = ["Nonlinear_Dynamic_Analysis_WorldGM_TaiwanAdjustedMoreSection_MoreYFeature_MCE_2001-3000"]
DEFAULT_CKPT_DIR = Path("../Results/Nonlinear_Dynamic_Analysis_WorldGM_TaiwanAdjustedMoreSection_MoreYFeature_MCE")


class SplitError(ValueError):
    pass


def structure_key(path):
    """'../Data/<dataset>/<structure>' (either slash style) -> '<dataset>/<structure>'"""
    parts = str(path).replace("\\", "/").rstrip("/").split("/")
    if len(parts) < 2:
        raise SplitError(f"Cannot read dataset and structure name from: {path}")
    return "/".join(parts[-2:])


def load_split(ckpt_dir):
    """Return {group: {'<dataset>/<structure>': (sampled node indexes)}}, in the recorded order."""
    split_path = Path(ckpt_dir) / SPLIT_FILE
    if not split_path.exists():
        raise SplitError(f"{split_path} not found: this checkpoint has no record of its sampled nodes.")
    with open(split_path) as f:
        record = json.load(f)
    split = {group: {structure_key(p): tuple(index) for p, index in record[group].items()} for group in GROUPS}

    count = sum(len(split[group]) for group in GROUPS)
    if len(set().union(*split.values())) != count or count != sum(len(record[group]) for group in GROUPS):
        raise SplitError(f"{split_path}: the same structure is listed more than once.")
    return split


def save_split(ckpt_dir, split):
    """Paths are always written as '../Data/...', so the file does not depend on --data_root."""
    record = {group: {f"../Data/{structure_key(p)}": list(index) for p, index in split[group].items()} for group in GROUPS}
    with open(Path(ckpt_dir) / SPLIT_FILE, "w") as f:
        json.dump(record, f, indent=4)


def check_structures(keys, data_root):
    """Stop before loading anything if a structure folder or one of its files is missing."""
    missing = [key for key in keys if not all(os.path.isfile(os.path.join(data_root, key, name)) for name in REQUIRED_FILES)]
    if missing:
        lines = [f"{len(missing)} structures are missing or incomplete under {data_root}:"]
        for dataset_name, num in Counter(key.split("/")[0] for key in missing).items():
            example = next(key for key in missing if key.startswith(dataset_name + "/"))
            lines.append(f"  {dataset_name}: {num} (e.g. {example.split('/')[1]})")
        raise SplitError("\n".join(lines))


def resolve_data_args(args):
    """Fill in the dataset, checkpoint folder and comment that were not given on the command line.

    dataset_name is the main dataset, other_datasets are extra ones. With split_from,
    both come from that checkpoint, and values given explicitly have to agree with it.
    Return the split, or None when a new one has to be drawn.
    """
    if args.split_from is None:
        use_default = args.dataset_name is None
        if use_default:
            args.dataset_name = DEFAULT_DATASET
        if args.other_datasets is None:
            args.other_datasets = list(DEFAULT_OTHER_DATASETS) if use_default else []
        if args.ckpt_dir is None:
            args.ckpt_dir = DEFAULT_CKPT_DIR if use_default else Path("../Results") / args.dataset_name
        if args.comment is None:
            args.comment = "new split"
        return None

    split = load_split(args.split_from)
    with open(Path(args.split_from) / "training_args.json") as f:
        source = json.load(f)

    keys = [key for group in GROUPS for key in split[group]]
    if {key.split("/")[0] for key in keys} != {source["dataset_name"], *source["other_datasets"]}:
        raise SplitError(f"{args.split_from}: the datasets in training_args.json and {SPLIT_FILE} do not agree.")

    expected = {"dataset_name": source["dataset_name"], "other_datasets": source["other_datasets"], "data_num": len(keys)}
    for name, value in expected.items():
        given = getattr(args, name)
        same = given is None or (sorted(given) == sorted(value) if name == "other_datasets" else given == value)
        if not same:
            raise SplitError(f"--{name} does not agree with --split_from.\n  given:      {given}\n  split_from: {value}")
        setattr(args, name, value)

    if args.ckpt_dir is None:
        args.ckpt_dir = Path(args.split_from).parent
    if args.comment is None:
        args.comment = f"split from {Path(args.split_from).name}"
    return split
