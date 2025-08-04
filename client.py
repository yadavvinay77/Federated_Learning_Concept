import sys
import torch
import flwr as fl
import numpy as np
from torchvision import datasets, transforms
from torch import nn, optim
from torch.utils.data import DataLoader, Subset

# Get client ID
cid = sys.argv[1] if len(sys.argv) > 1 else "0"
print(f"🧠 Starting client ID: {cid}")

# Prepare a local subset of MNIST for each client
def load_data(cid):
    transform = transforms.Compose([transforms.ToTensor()])
    full_dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)

    # Partition: each client gets 1/3 of the data
    total_size = len(full_dataset)
    part_size = total_size // 3
    start = int(cid) * part_size
    end = start + part_size
    subset = Subset(full_dataset, list(range(start, end)))

    return DataLoader(subset, batch_size=32, shuffle=True)

train_loader = load_data(cid)

# Define CNN Model
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(-1, 32 * 7 * 7)
        return self.fc(x)

model = CNN()

# Flower Client
class FLClient(fl.client.NumPyClient):
    def get_parameters(self, config=None):
        return [val.cpu().numpy() for val in model.state_dict().values()]

    def set_parameters(self, parameters):
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(1):  # Only 1 epoch for demo
            for x, y in train_loader:
                optimizer.zero_grad()
                output = model(x)
                loss = loss_fn(output, y)
                loss.backward()
                optimizer.step()
        return self.get_parameters(), len(train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        model.eval()
        loss_fn = nn.CrossEntropyLoss()
        loss, correct = 0.0, 0
        with torch.no_grad():
            for x, y in train_loader:
                output = model(x)
                loss += loss_fn(output, y).item() * x.size(0)
                pred = output.argmax(dim=1)
                correct += (pred == y).sum().item()
        accuracy = correct / len(train_loader.dataset)
        return loss / len(train_loader.dataset), len(train_loader.dataset), {"accuracy": accuracy}

# Start the Flower client using updated API
if __name__ == "__main__":
    fl.client.start_client(
        server_address="localhost:8080",
        client=FLClient().to_client()
    )
