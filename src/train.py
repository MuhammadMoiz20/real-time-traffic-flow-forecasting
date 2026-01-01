import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from src.model import SpatioTemporalGraphNetwork
from src.data import TrafficDataset


def train_model(num_nodes=10, num_timesteps=12, batch_size=2, epochs=10, lr=0.001):
    """
    Train the spatio-temporal graph network
    """
    device = torch.device('cpu')
    model = SpatioTemporalGraphNetwork(num_nodes, 16, hidden_dim=32, output_dim=1, num_timesteps=num_timesteps)
    model.to(device)

    dataset = TrafficDataset(num_nodes=num_nodes, num_timesteps=num_timesteps, batch_size=batch_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, edge_attr, adj_matrix in dataloader:
            x, edge_attr, adj_matrix = x.to(device), edge_attr.to(device), adj_matrix.to(device)
            optimizer.zero_grad()
            output = model(x, edge_attr, adj_matrix)
            loss = criterion(output, x)  # simple reconstruction loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f'Epoch {epoch+1}, Loss: {total_loss:.4f}')

    return model

if __name__ == '__main__':
    train_model()
