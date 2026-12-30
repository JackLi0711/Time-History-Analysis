import os
import torch
import random

from tqdm import tqdm
from os.path import join
from torch.utils.data import Dataset


class GroundMotionDataset(Dataset):
    def __init__(self, folder="Linear_Dynamic_Analysis", graph_type="NodeAsNode", data_num=5, timesteps=2000, other_folders=[], data_root="../Data", structures=None):
        # structures: ["<dataset>/<structure>", ...], load exactly these in this order instead of drawing data_num from the folders
        self.root = data_root
        folder = join(self.root, folder)
        other_folders = [join(self.root, other_folder) for other_folder in other_folders]
        self.folder = folder
        self.other_folders = other_folders
        self.data_num = data_num
        self.structures = structures
        self.graphs = self.load(self.folder, graph_type, data_num, timesteps)


    def load(self, folder, graph_type, data_num, timesteps):
        max_steps = 2000
        batch = 10
        graphs = []

        if self.structures is not None:
            selected_folders = [join(self.root, s) for s in self.structures]
        else:
            # random.seed(731)
            all_folders = os.listdir(folder)
            all_folders = [join(folder, f) for f in all_folders]
            for other_folder in self.other_folders:
                other_folders = os.listdir(other_folder)
                other_folders = [join(other_folder, f) for f in other_folders]
                all_folders += other_folders
            
            random.shuffle(all_folders)
            selected_folders = all_folders[:data_num]
        for folder_name in tqdm(selected_folders):
            gm_path_1 = join(folder_name, "ground_motion_1.txt")
            gm_path_2 = join(folder_name, "ground_motion_2.txt")
            graph_path = join(folder_name, f"structure_graph_{graph_type}.pt")
            if os.path.exists(graph_path) == False:
                print(f"There's no {graph_path}!")
                continue

            ground_motion_1 = torch.zeros((max_steps, batch))
            ground_motion_2 = torch.zeros((max_steps, batch))
            with open(gm_path_1, "r") as f:
                for index, line in enumerate(f.readlines()):
                    i, j = index//10, index%10
                    ground_motion_1[i, j] = float(line.split()[1])

            with open(gm_path_2, "r") as f:
                for index, line in enumerate(f.readlines()):
                    i, j = index//10, index%10
                    ground_motion_2[i, j] = float(line.split()[1])

            graph = torch.load(graph_path)
            graph.path = folder_name
            graph.ground_motion_1 = ground_motion_1[:timesteps, :]
            graph.ground_motion_2 = ground_motion_2[:timesteps, :]
            
            # AbsAcc = RelAcc + GroundMotionAcc (PISA outputs response every 10 steps: 0, 10, 20,...)
            new_y = torch.zeros(graph.y.shape)
            new_y[:, :, 0] = graph.y[:, :, 0] + graph.ground_motion_1[:, 0]  # torch.mean(graph.ground_motion_1, dim=1)
            new_y[:, :, 1] = graph.y[:, :, 1] + graph.ground_motion_2[:, 0]  # torch.mean(graph.ground_motion_2, dim=1)
            new_y[:, :, 2:] = graph.y[:, :, 2:]
            graph.y = new_y

            x_span_num = int(graph.x[0, 0].item() - 1)
            story_num = int(graph.x[0, 1].item() - 1)
            z_span_num = int(graph.x[0, 2].item() - 1)
            geometry = f"X{x_span_num}_Z{z_span_num}_Y{story_num}"
            graph.geometry = geometry

            graphs.append(graph)

        return graphs


    def __len__(self):
        return len(self.graphs)


    def __getitem__(self, i):
        return self.graphs[i]

