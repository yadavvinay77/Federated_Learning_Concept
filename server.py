# server.py
import flwr as fl
from utils import CNN
import torch

# Custom FedAvg strategy that saves the global model after each round
class SaveModelStrategy(fl.server.strategy.FedAvg):
    def aggregate_fit(self, rnd, results, failures):
        aggregated_weights, _ = super().aggregate_fit(rnd, results, failures)

        if aggregated_weights is not None:
            model = CNN()
            weights_dict = zip(model.state_dict().keys(), aggregated_weights)
            model.load_state_dict({k: torch.tensor(v) for k, v in weights_dict})
            torch.save(model.state_dict(), f"global_model_round_{rnd}.pth")
            print(f"✅ Global model saved after round {rnd}")

        return aggregated_weights, {}

if __name__ == "__main__":
    strategy = SaveModelStrategy(
        fraction_fit=1.0,
        min_fit_clients=3,
        min_available_clients=3,
    )

    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
    )
