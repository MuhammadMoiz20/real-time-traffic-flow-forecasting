import torch
import numpy as np
import random
from torch.utils.data import Dataset


class TrafficDataset(Dataset):
    """
    Synthetic traffic dataset with spatio-temporal features
    """
    def __init__(self, num_nodes=10, num_timesteps=12, batch_size=2, seed=42):
        self.num_nodes = num_nodes
        self.num_timesteps = num_timesteps
        self.batch_size = batch_size
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        # Generate adjacency matrix (connected graph)
        self.adj_matrix = self._generate_adjacency(num_nodes)
        self.edge_attr = self._generate_edge_attr(num_nodes)

    def _generate_adjacency(self, num_nodes):
        """
        Generate a sparse adjacency matrix for a connected graph
        """
        adj = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            neighbors = [i-1, i+1]
            for n in neighbors:
                if 0 <= n < num_nodes:
                    adj[i, n] = 1.0
        return torch.from_numpy(adj).float()

    def _generate_edge_attr(self, num_nodes):
        """
        Generate edge attributes (weather, events, etc.)
        """
        num_edges = num_nodes * 2  # each node has 2 neighbors (approx)
        edge_attr = self.rng.rand(num_edges, 16)  # 16 features
        return torch.from_numpy(edge_attr).float()

    def __len__(self):
        return self.batch_size

    def __getitem__(self, idx):
        """
        Return synthetic traffic data
        """
        # Traffic volume (B, T, N, D)
        x = self.rng.rand(self.batch_size, self.num_timesteps, self.num_nodes, 16)
        x = torch.from_numpy(x).float()

        # Edge attributes (B, num_edges, 16)
        edge_attr = self.edge_attr.unsqueeze(0).repeat(self.batch_size, 1, 1)

        # Adjacency matrix (B, N, N)
        adj_matrix = self.adj_matrix.unsqueeze(0).repeat(self.batch_size, 1, 1)

        return x, edge_attr, adj_matrix
