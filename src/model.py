import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Mock GCNConv since torch_geometric is not available
class GCNConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Linear(in_channels, out_channels)

    def forward(self, x, edge_index=None, edge_weight=None):
        # Simple linear transformation for testing
        return self.conv(x)


class DynamicEdgeWeighting(nn.Module):
    """
    Dynamically weights edges based on contextual features (weather, events, etc.)
    """
    def __init__(self, in_features, edge_dim=16):
        super().__init__()
        self.edge_weight_proj = nn.Linear(in_features, edge_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, edge_attr, adj_matrix):
        """
        :param edge_attr: (batch_size, num_edges, in_features)
        :param adj_matrix: (batch_size, num_nodes, num_nodes)
        :return: weighted adjacency matrix
        """
        weights = self.sigmoid(self.edge_weight_proj(edge_attr))
        # Apply weights to adjacency matrix
        # Ensure weights shape matches adj_matrix: (B, num_edges) -> (B, 1, num_edges) for broadcasting
        # But adj_matrix is (B, N, N), so we need to reshape weights to (B, N, N)
        # For simplicity, we'll assume num_edges == N*N (dense graph) and reshape accordingly
        B, num_edges, _ = edge_attr.shape
        N = int(np.sqrt(num_edges))  # assuming square graph
        if num_edges != N * N:
            # Pad or truncate to make it square
            if num_edges < N * N:
                padding = torch.zeros(B, N * N - num_edges, 1).to(edge_attr.device)
                weights = torch.cat([weights, padding], dim=1)
            else:
                weights = weights[:, :N * N, :]
        weights = weights.view(B, N, N)  # reshape to (B, N, N)
        weighted_adj = adj_matrix * weights
        return weighted_adj


class TemporalAttention(nn.Module):
    """
    Temporal attention mechanism for time-series modeling
    """
    def __init__(self, feature_dim, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = nn.Linear(feature_dim, feature_dim)
        self.k_proj = nn.Linear(feature_dim, feature_dim)
        self.v_proj = nn.Linear(feature_dim, feature_dim)
        self.out_proj = nn.Linear(feature_dim, feature_dim)

    def forward(self, x):
        """
        :param x: (batch_size, seq_len, feature_dim)
        :return: (batch_size, seq_len, feature_dim)
        """
        B, T, D = x.shape
        q = self.q_proj(x)  # (B, T, D)
        k = self.k_proj(x)  # (B, T, D)
        v = self.v_proj(x)  # (B, T, D)

        # Compute attention scores
        attn_scores = torch.matmul(q, k.transpose(1, 2)) / (D ** 0.5)  # (B, T, T)
        attn_weights = F.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn_weights, v)  # (B, T, D)
        return self.out_proj(out)


class SpatioTemporalGraphNetwork(nn.Module):
    """
    Main spatio-temporal graph network for traffic flow forecasting
    """
    def __init__(self, num_nodes, input_dim, hidden_dim=32, output_dim=1, num_timesteps=12, num_layers=2):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_timesteps = num_timesteps
        self.num_layers = num_layers

        # Dynamic edge weighting
        self.edge_weighter = DynamicEdgeWeighting(input_dim)

        # GCN layers
        self.gcn_layers = nn.ModuleList([
            GCNConv(input_dim, hidden_dim) if i == 0 else GCNConv(hidden_dim, hidden_dim)
            for i in range(num_layers)
        ])

        # Temporal attention
        self.temporal_attention = TemporalAttention(hidden_dim)

        # Multi-resolution aggregation
        self.res_aggregator = nn.Linear(hidden_dim * num_layers, hidden_dim)

        # Output layer
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_attr, adj_matrix):
        """
        :param x: (batch_size, num_timesteps, num_nodes, input_dim)
        :param edge_attr: (batch_size, num_edges, input_dim) - contextual features
        :param adj_matrix: (batch_size, num_nodes, num_nodes) - base adjacency
        :return: (batch_size, num_timesteps, num_nodes, output_dim)
        """
        B, T, N, D = x.shape
        x = x.permute(0, 2, 1, 3)  # (B, N, T, D)
        x = x.reshape(B * N, T, D)  # (B*N, T, D)

        # Apply temporal attention
        x = self.temporal_attention(x)  # (B*N, T, D)
        x = x.reshape(B, N, T, D)  # (B, N, T, D)
        x = x.permute(0, 2, 1, 3)  # (B, T, N, D)

        # Apply dynamic edge weighting
        weighted_adj = self.edge_weighter(edge_attr, adj_matrix)  # (B, N, N)

        # Apply GCN layers
        for i in range(self.num_layers):
            x = x.permute(0, 2, 1, 3)  # (B, T, N, D)
            x = x.reshape(B * T, N, D)  # (B*T, N, D)
            x = self.gcn_layers[i](x, weighted_adj)  # (B*T, N, D)
            x = x.reshape(B, T, N, D)  # (B, T, N, D)
            x = x.permute(0, 2, 1, 3)  # (B, N, T, D)

        # Multi-resolution aggregation
        x = x.reshape(B, N, T, D)  # (B, N, T, D)
        x = x.permute(0, 2, 1, 3)  # (B, T, N, D)
        x = x.reshape(B * T, N, D)  # (B*T, N, D)
        x = self.res_aggregator(x)  # (B*T, N, D)
        x = x.reshape(B, T, N, D)  # (B, T, N, D)

        # Output layer
        x = self.output_layer(x)  # (B, T, N, output_dim)
        return x