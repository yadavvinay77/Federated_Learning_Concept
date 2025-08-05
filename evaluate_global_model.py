import torch
from utils import CNN
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

model = CNN()
model.load_state_dict(torch.load("global_model_round_3.pth"))
model.eval()

transform = transforms.Compose([transforms.ToTensor()])
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=32)

correct, total = 0, 0
with torch.no_grad():
    for x, y in test_loader:
        output = model(x)
        pred = output.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

print(f"🧠 Final accuracy: {correct / total:.4f}")
