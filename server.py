# server.py
import flwr as fl
from utils import CNN
from flwr.common import parameters_to_ndarrays
import torch

class SaveModelStrategy(fl.server.strategy.FedAvg):
    def aggregate_fit(self, rnd, results, failures):
        aggregated_parameters, _ = super().aggregate_fit(rnd, results, failures)

        if aggregated_parameters is not None:
            model = CNN()
            aggregated_weights_list = parameters_to_ndarrays(aggregated_parameters)
            weights_dict = zip(model.state_dict().keys(), aggregated_weights_list)
            model.load_state_dict({k: torch.tensor(v) for k, v in weights_dict})
            torch.save(model.state_dict(), f"global_model_round_{rnd}.pth")
            print(f"✅ Global model saved after round {rnd}")

        return aggregated_parameters, {}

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