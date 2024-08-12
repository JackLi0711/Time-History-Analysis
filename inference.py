import os
import sys
#sys.path.append("../")
import json
import torch
import random
import logging
import numpy as np

from pathlib import Path
from argparse import ArgumentParser
from torch_geometric.loader import DataLoader
from copy import deepcopy
from torch.utils.data import random_split

from Models.LSTM import *
from Models.losses import *
from Utils import dataset, accuracy, normalization


def load_checkpoint(ckpt_dir, device, logger):
    json_path = ckpt_dir / "training_args.json"
    args_json = json.loads(open(json_path, 'r').read())

    args = ArgumentParser().parse_args()
    args_dict = vars(args)
    args_dict.update(args_json)

    norm_dict_path = ckpt_dir / "norm_dict.json"
    norm_dict = json.loads(open(norm_dict_path, 'r').read())

    model_path = ckpt_dir / "model.pt"
    model_kwargs = {"node_dim": 35, "edge_dim": 4, 
                    "gnn_num_layers": args.gnn_num_layers, "head_num": args.head_num,
                    "gnn_hidden_dim": args.gnn_hidden_dim, "latent_dim": args.latent_dim,
                    "graph_lstm_hidden_dim": args.graph_lstm_hidden_dim, "graph_lstm_num_layers": args.graph_lstm_num_layers,
                    "node_lstm_hidden_dim": args.node_lstm_hidden_dim, "node_lstm_num_layers": args.node_lstm_num_layers,
                    "ground_motion_dim": 20, "output_dim": 18, "device": device}
    model = GraphLSTM(**model_kwargs).to(device)
    logger.info(f"--- Loading GraphLSTM from: {str(model_path)}")
    model.load_state_dict(torch.load(model_path, map_location=torch.device(device)))
    model.eval()

    return args, norm_dict, model


def normalize(dset, norm_dict):
    for graph in dset:
        x_grid_num = np.max(graph.x[:, 3].numpy()).astype(int)
        story_num = np.max(graph.x[:, 4].numpy()).astype(int)
        z_grid_num = np.max(graph.x[:, 5].numpy()).astype(int)
        x_span_length = np.max(graph.x[:, 23].numpy()).astype(int) * 1000
        z_span_length = np.max(graph.x[:, 31].numpy()).astype(int) * 1000
        graph.geometry = (x_grid_num, story_num, z_grid_num, x_span_length, z_span_length)

        gm_X_direction = graph.gm_X_name.split('_')[-1].replace('.txt', '')
        gm_Z_direction = "FP" if gm_X_direction == 'FN' else "FN"
        graph.gm_Z_name = graph.gm_X_name.replace(gm_X_direction, gm_Z_direction)
    
        graph.x[:, :3] /= norm_dict["grid_num"]
        graph.x[:, 3:6] /= norm_dict["coord"]
        graph.x[:, 11:14] /= norm_dict["period"]
        graph.x[:, 14:23] /= norm_dict["modal_shape"]
        graph.x[:, list(range(23, 35, 2))] /= norm_dict["elem_length"]
        graph.x[:, list(range(24, 35, 2))] /= norm_dict["moment"]

        graph.y[:, :, 0:2] /= norm_dict["acc"]
        graph.y[:, :, 2:4] /= norm_dict["vel"]
        graph.y[:, :, 4:6] /= norm_dict["disp"]
        graph.y[:, :, 6:12] /= norm_dict["moment"]
        graph.y[:, :, 12:18] /= norm_dict["shear"]

        graph.edge_attr[:, 0] /= norm_dict["elem_length"]
        graph.edge_attr[:, 3] /= norm_dict["moment"]
        
        graph.ground_motions = torch.cat([graph.ground_motion_1, graph.ground_motion_2], dim=1)
        graph.ground_motions = graph.ground_motions.unsqueeze(0)
        graph.ground_motions /= norm_dict["ground_motion"]
        
    return dset


def load_dataset(folder, graph_type, data_num, timesteps, other_folders, norm_dict, logger):   
    dset = dataset.GroundMotionDataset(folder, graph_type, data_num, timesteps, other_folders)
    logger.info(f"Number of structural graph: {len(dset)}")
    logger.info(f"first graph data before normalization: {dset[0]}\n")

    dataset_normed = normalize(deepcopy(dset), norm_dict)
    logger.info(f"first graph data after normalization: {dataset_normed[0]}\n")

    return dataset_normed


def get_target_accuracy(output, y):
    target_dict = {"Acc": [0, 2], "Vel": [2, 4], "Disp": [4, 6], "Mz": [6, 12], "Sy": [12, 18]}
    overall_accuracy_dict = {target: 0 for target in target_dict.keys()}
    peak_accuracy_dict = {target: 0 for target in target_dict.keys()}
    
    for target, (y_start, y_end) in target_dict.items():
        overall_acc = accuracy.R2_score(output[:, :, y_start:y_end], y[:, :, y_start:y_end])
        peak_acc = accuracy.peak_R2_score(output[:, :, y_start:y_end], y[:, :, y_start:y_end])
        overall_accuracy_dict[target] = overall_acc.item()
        peak_accuracy_dict[target] = peak_acc.item()
    
    return overall_accuracy_dict, peak_accuracy_dict


def get_loggings(ckpt_dir):
	logger = logging.getLogger(name='GraphLSTM')
	logger.setLevel(level=logging.INFO)
    
	# set formatter
	formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
	
    # console handler
	stream_handler = logging.StreamHandler()
	stream_handler.setFormatter(formatter)
	logger.addHandler(stream_handler)
	
    # file handler
	file_handler = logging.FileHandler(ckpt_dir / "inference_record_GroundMotionExtrapolation.log")
	file_handler.setFormatter(formatter)
	logger.addHandler(file_handler)
	return logger


def set_random_seed(SEED: int):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True




def inference():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path("../Results/2023_03_26__10_35_37")
    logger = get_loggings(ckpt_dir)
    args, norm_dict, model = load_checkpoint(ckpt_dir, device, logger)

    dataset_normed = load_dataset(folder="Nonlinear_Dynamic_Analysis_CWA_TaiwanSection_BSE-1_GroundMotionExtrapolation",
                                  graph_type="NodeAsNode",
                                  data_num=30,
                                  timesteps=1400,
                                  other_folders=[],
                                  norm_dict=norm_dict, 
                                  logger=logger)
    
    graph_loader = DataLoader(dataset_normed, batch_size=1, shuffle=False)
    graph_batch = next(iter(graph_loader))
    logger.info(f"one graph batch: {graph_batch}\n")
    #logger.info(f"graph ptr: {graph_batch.ptr}\n")

    overall_accuracy_record = {}
    target_accuracy_record = {}
    with torch.no_grad():
        for batch in graph_loader:
            batch = batch.to(device)
            sampled_index_batch = [None]
            output, _ = model(batch.x, batch.edge_index, batch.edge_attr, 
                              batch.batch, batch.ptr, sampled_index_batch, 
                              batch.ground_motions, sample_node=False)
            
            geometry = "_".join([str(i) for i in batch.geometry[0]])
            gm_name = batch.gm_X_name[0].split("\\")[-2]
            overall_accuracy_record[f"{geometry}_{gm_name}"] = []
            target_accuracy_record[f"{geometry}_{gm_name}"] = [[], []]
            
            R2_acc = accuracy.R2_score(output, batch.y)
            peak_acc = accuracy.peak_R2_score(output, batch.y)
            overall_accuracy_record[f"{geometry}_{gm_name}"] = [R2_acc.item(), peak_acc.item()]
            logger.critical(f"GEOMETRY - {geometry} / GM - {gm_name}")
            logger.critical(f"OVERALL - R2_acc: {R2_acc:.3f}, peak_acc: {peak_acc:.3f}")
            
            target_overall_acc, target_peak_acc = get_target_accuracy(output, batch.y)
            target_accuracy_record[f"{geometry}_{gm_name}"][0] = [acc for target, acc in target_overall_acc.items()]
            content = ["TARGET(ALL) - "]
            content += [f"{target}: {acc:.3f}, " for target, acc in target_overall_acc.items()]
            logger.critical("".join(content))

            target_accuracy_record[f"{geometry}_{gm_name}"][1] = [acc for target, acc in target_peak_acc.items()]
            content = ["TARGET(PEAK) -"]
            content += [f"{target}: {acc:.3f}, " for target, acc in target_peak_acc.items()]
            content += "\n"
            logger.critical("".join(content))

            #output = output.cpu().numpy()

    inference_accuracy = [overall_accuracy_record, target_accuracy_record]
    with open(ckpt_dir / "inference_accuracy_GroundMotionExtrapolation.txt", 'w') as f:
        json.dump(inference_accuracy, f)


def data_distribution():
    set_random_seed(731)
    dset = dataset.GroundMotionDataset(folder="Nonlinear_Dynamic_Analysis_WorldGM_TaiwanSection_BSE-2",
                                    graph_type="NodeAsNode",
                                    data_num=2000,
                                    timesteps=1400,
                                    other_folders=["Nonlinear_Dynamic_Analysis_WorldGM_TaiwanSection_BSE-1"])
    dataset_norm, norm_dict = normalization.normalize_dataset(dset, random_sample=True)
    data_num = len(dataset_norm)

    train_ratio, valid_ratio, test_ratio = [0.7, 0.2, 0.1]
    train_num, valid_num = int(data_num*train_ratio), int(data_num*valid_ratio)
    test_num = data_num - train_num - valid_num
    train_index, valid_index, test_index = random_split(list(range(data_num)), [train_num, valid_num, test_num])

    train_dataset = [dataset_norm[i] for i in list(train_index)]  # len: 1399
    valid_dataset = [dataset_norm[i] for i in list(valid_index)]  # len: 399
    test_dataset = [dataset_norm[i] for i in list(test_index)]    # len: 201
    print(f"train: {len(train_dataset)}, valid: {len(valid_dataset)}, test: {len(test_dataset)}")

    train_data_paths = [graph.path for graph in train_dataset]
    valid_data_paths = [graph.path for graph in valid_dataset]
    test_data_paths = [graph.path for graph in test_dataset]
    data_paths = {"train": train_data_paths, "valid": valid_data_paths, "test": test_data_paths}
    with open('data_path.json', 'w') as f:
        json.dump(data_paths, f)




if __name__ == "__main__":
    inference()
    #data_distribution()
    pass
