# 🧠 Federated Learning Concept with Flower and PyTorch

A hands-on demonstration of **Federated Learning** using PyTorch and [Flower (FLWR)](https://flower.dev/) on a local machine with multiple simulated clients. Each client trains a **Convolutional Neural Network (CNN)** model on its local data, and a central server aggregates the results, emulating a real-world privacy-preserving FL environment.

---

## 📂 Project Structure

```
Federated_Learning_Concept/
│
├── client.py                # Federated client logic with CNN model training
├── server.py                # Federated server setup and aggregation strategy
├── utils.py                 # CNN model definition
├── run_all.py               # Script to run server + clients in parallel
├── evaluate_global_model.py # Script to evaluate the final global model
├── requirements.txt         # Python dependencies
├── .gitignore               # Ignored files and folders
├── README.md                # Project overview and usage instructions
└── .github/workflows/ci.yml # CI pipeline using GitHub Actions
```

---

## ⚙️ Features

- 🖥️ **Simulated multi-client setup** on a single machine
- 🧠 **Custom CNN model** for local training
- 🔁 **Federated Averaging (FedAvg)** for global aggregation
- 🔒 **Privacy-preserving learning** with no data sharing
- ✅ **CI/CD Pipeline** using GitHub Actions for automatic validation
- 📈 **Model checkpoints** and logging support
- 📦 Ready for scaling to real-world FL applications

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/yadavvinay77/Federated_Learning_Concept.git
cd Federated_Learning_Concept
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃‍♂️ Running the server and Simulate 3 Clients by

```bash
python run_all.py
```
This will:

-Start the server

-Launch 3 parallel clients

-Save the global model after each round

```
### Evaluate Final Model:

```bash
python evaluate_global_model.py
```
### Getting the outcome of trained model 
```
🧠 Final accuracy: 0.9862
```
Clients will connect to the server, train locally, and update the global model iteratively.

---

## 🛠️ CI/CD Integration

This project includes a GitHub Actions pipeline:

- Installs dependencies
- Runs basic script validation on `client.py` and `server.py`

Located at: `.github/workflows/ci.yml`

---

## 📁 Datasets

- You can plug in any small dataset (e.g., MNIST, CIFAR-10, AG News).
- Each client should load a **different partition** of the dataset for local training.

---

## 📬 Notifications (Optional)

You can integrate email or Slack alerts using the [`notifiers`](https://github.com/liiight/notifiers) package.

Let me know if you'd like this preconfigured.

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first to discuss what you would like to change or improve.

---

## 📄 License

MIT License © 2025 [Vinaykumar Yadav](https://github.com/yadavvinay77)