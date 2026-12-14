"""Project 3: predict tomorrow's maximum temperature in Lahore with a PyTorch neural network.
Optuna tunes the network and MLflow tracks every experiment.

Run it after main.py:     python train_pytorch.py
Then look at the runs:    mlflow ui      (open http://localhost:5000)
"""

import copy
import json
import os
import sqlite3
from pathlib import Path

os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"  # keep the terminal output short

import matplotlib
matplotlib.use("Agg")  # save charts as files instead of opening a window
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from load import DATABASE_FILE, TABLE_NAME

HERE = Path(__file__).parent
OUTPUT_DIR = HERE / "outputs"
EXPERIMENT = "lahore-temperature-pytorch"
SEED = 42          # same seed every time, so every run gives the same numbers
N_TRIALS = 20      # how many settings Optuna tries
MAX_EPOCHS = 100
PATIENCE = 10      # early stopping: stop if validation loss hasn't improved for 10 epochs

# Same features as Project 2, so the results can be compared fairly
NUMERIC_FEATURES = ["temp_max", "temp_min", "rainfall", "humidity", "wind_speed", "temp_max_yesterday"]
CATEGORICAL_FEATURES = ["month", "season"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "temp_max_tomorrow"

# Our first design from the proposal: 2 hidden layers (64 -> 32), Adam, learning rate 0.001, batch size 32
PROPOSAL_DESIGN = {"hidden_layers": 2, "neurons": 64, "dropout": 0.0,
                   "learning_rate": 0.001, "batch_size": 32, "optimizer": "Adam"}
OPTIMIZERS = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW, "RMSprop": torch.optim.RMSprop}


# ------------------------------------------------------------------ data
def load_data():
    """Read the clean data from SQLite and add the lag feature and the target (same as Project 2)."""
    connection = sqlite3.connect(DATABASE_FILE)
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME} ORDER BY date", connection, parse_dates=["date"])
    connection.close()
    df["temp_max_yesterday"] = df["temp_max"].shift(1)  # lag feature: the day before
    df[TARGET] = df["temp_max"].shift(-1)               # target: the day after
    return df.dropna(subset=[TARGET])  # the last day has no "tomorrow"


def make_preprocess():
    """Scale the numbers and one-hot encode month/season. Always fitted on training data only."""
    return ColumnTransformer([
        ("numbers", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])


def to_tensor(values):
    return torch.tensor(np.asarray(values), dtype=torch.float32)


df = load_data()
train = df[df["date"].dt.year <= 2023]  # 2020-2023: train while tuning
val = df[df["date"].dt.year == 2024]    # 2024: early stopping and choosing the best settings
test = df[df["date"].dt.year == 2025]   # 2025: used once, at the very end
print(f"Rows: train 2020-2023: {len(train)} | validation 2024: {len(val)} | test 2025: {len(test)}")

preprocess = make_preprocess()
X_train = to_tensor(preprocess.fit_transform(train[FEATURES]))  # fitted on 2020-2023 only (no leakage)
X_val = to_tensor(preprocess.transform(val[FEATURES]))
y_train, y_val = to_tensor(train[TARGET]), to_tensor(val[TARGET])


# ------------------------------------------------------------------ model
def layer_sizes(config):
    """Each hidden layer has half the neurons of the one before, e.g. 2 layers from 64 -> [64, 32]."""
    return [config["neurons"] // (2 ** i) for i in range(config["hidden_layers"])]


class MLP(nn.Module):
    """Feed-forward network: inputs -> hidden layers (Linear + ReLU + Dropout) -> 1 output (temperature)."""

    def __init__(self, n_inputs, hidden_sizes, dropout):
        super().__init__()
        layers, size_in = [], n_inputs
        for size in hidden_sizes:
            layers += [nn.Linear(size_in, size), nn.ReLU(), nn.Dropout(dropout)]
            size_in = size
        layers.append(nn.Linear(size_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


def scores(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"mae": mean_absolute_error(actual, predicted), "mse": mse,
            "rmse": float(np.sqrt(mse)), "r2": r2_score(actual, predicted)}


def predict(model, X):
    model.eval()            # evaluation mode: dropout switched off
    with torch.no_grad():   # no gradients needed when only predicting
        return model(X).numpy()


def train_network(config, X, y, X_check=None, y_check=None, epochs=MAX_EPOCHS):
    """Train one network with mini-batches.
    With a validation set it uses early stopping and keeps the best epoch; without one it trains a fixed number of epochs.
    Returns the model, the loss history and the best epoch."""
    torch.manual_seed(SEED)
    model = MLP(X.shape[1], layer_sizes(config), config["dropout"])
    model.net[-1].bias.data.fill_(float(y.mean()))  # start predictions at the average temperature
    optimizer = OPTIMIZERS[config["optimizer"]](model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.MSELoss()
    batches = DataLoader(TensorDataset(X, y), batch_size=config["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))

    best_loss, best_weights, best_epoch, history = float("inf"), None, epochs, []
    for epoch in range(1, epochs + 1):
        model.train()  # training mode: dropout switched on
        total = 0.0
        for xb, yb in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)  # forward pass + loss
            loss.backward()                # backpropagation
            optimizer.step()               # update the weights
            total += loss.item() * len(xb)
        train_loss = total / len(X)

        if X_check is None:  # final training: no validation set, fixed number of epochs
            history.append((train_loss, None))
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            continue

        val_loss = float(np.mean((predict(model, X_check) - y_check.numpy()) ** 2))  # model.eval() inside predict()
        history.append((train_loss, val_loss))
        mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)
        if val_loss < best_loss:
            best_loss, best_weights, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break  # early stopping

    if best_weights is not None:
        model.load_state_dict(best_weights)  # keep the weights from the best epoch
    return model, history, best_epoch


def loss_chart(history, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(history) + 1), [h[0] for h in history], label="Training loss", color="#2a78d6")
    if history[0][1] is not None:
        ax.plot(range(1, len(history) + 1), [h[1] for h in history], label="Validation loss", color="#eb6834")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (°C²)")
    ax.set_title("Loss per epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ step 1 + 2: try settings, score them on 2024
def tuning_run(config, run_name, stage):
    """One MLflow run: train on 2020-2023, check on 2024, log settings, losses, scores and the loss chart."""
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("stage", stage)
        mlflow.log_params({**config, "hidden_sizes": str(layer_sizes(config)), "max_epochs": MAX_EPOCHS,
                           "patience": PATIENCE, "trained_on": "2020-2023"})
        model, history, best_epoch = train_network(config, X_train, y_train, X_val, y_val)
        val_scores = scores(y_val.numpy(), predict(model, X_val))
        mlflow.log_params({"epochs_run": len(history), "best_epoch": best_epoch})
        mlflow.log_metrics({f"val_{name}": value for name, value in val_scores.items()})

        chart = OUTPUT_DIR / f"{run_name}_loss.png"
        loss_chart(history, chart)
        mlflow.log_artifact(str(chart))
        chart.unlink()  # the chart is stored in MLflow, so the local copy is not needed
        print(f"  {run_name:<16} validation MAE {val_scores['mae']:.3f} °C   best epoch {best_epoch}")
        return val_scores["mae"], best_epoch


OUTPUT_DIR.mkdir(exist_ok=True)
mlflow.set_tracking_uri(f"sqlite:///{(HERE / 'mlflow.db').as_posix()}")
mlflow.set_experiment(EXPERIMENT)
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("\n1) The design from our proposal")
proposal_mae, proposal_epoch = tuning_run(PROPOSAL_DESIGN, "proposal-design", stage="baseline")

print(f"\n2) Optuna tuning: {N_TRIALS} trials, each one is an MLflow run")
best_epochs = {}


def objective(trial):
    config = {
        "hidden_layers": trial.suggest_int("hidden_layers", 1, 3),
        "neurons": trial.suggest_categorical("neurons", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "optimizer": trial.suggest_categorical("optimizer", list(OPTIMIZERS)),
    }
    val_mae, best_epochs[trial.number] = tuning_run(config, f"optuna-trial-{trial.number:02d}", stage="tuning")
    return val_mae


study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=N_TRIALS)

# Pick whichever settings did best on the validation year (2024)
if study.best_value < proposal_mae:
    best_config, best_epoch, best_val_mae = study.best_params, best_epochs[study.best_trial.number], study.best_value
else:
    best_config, best_epoch, best_val_mae = PROPOSAL_DESIGN, proposal_epoch, proposal_mae
print(f"\n3) Best settings (validation MAE {best_val_mae:.3f} °C, best epoch {best_epoch}): hidden layers "
      f"{layer_sizes(best_config)}, {best_config['optimizer']}, learning rate {best_config['learning_rate']:.5f}, "
      f"batch size {best_config['batch_size']}, dropout {best_config['dropout']:.2f}")


# ------------------------------------------------------------------ step 3: final model, tested once on 2025
print("   Retraining them on 2020-2024 and testing once on 2025...")
final_train = df[df["date"].dt.year <= 2024]  # same years the Random Forest learned from
final_preprocess = make_preprocess()
X_final = to_tensor(final_preprocess.fit_transform(final_train[FEATURES]))  # fitted on 2020-2024 only
X_test = to_tensor(final_preprocess.transform(test[FEATURES]))
y_final, y_test = to_tensor(final_train[TARGET]), to_tensor(test[TARGET])

with mlflow.start_run(run_name="best-model"):
    mlflow.set_tag("stage", "final")
    mlflow.log_params({**best_config, "hidden_sizes": str(layer_sizes(best_config)), "epochs": best_epoch,
                       "trained_on": "2020-2024"})
    model, history, _ = train_network(best_config, X_final, y_final, epochs=best_epoch)
    predicted = predict(model, X_test)
    test_scores = scores(y_test.numpy(), predicted)
    mlflow.log_metric("val_mae", best_val_mae)  # from choosing the settings on 2024
    mlflow.log_metrics({f"test_{name}": value for name, value in test_scores.items()})

    # Save the results in outputs/ (overwritten on every run, so a rerun never adds duplicate rows)
    pd.DataFrame([{"model": "PyTorch neural network", **{k: round(v, 3) for k, v in test_scores.items()}}]) \
        .to_csv(OUTPUT_DIR / "pytorch_test_metrics.csv", index=False)
    pd.DataFrame({
        "date": (test["date"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),  # the day being predicted
        "actual_temp_max": test[TARGET].values,
        "predicted_temp_max": predicted.round(1),
    }).to_csv(OUTPUT_DIR / "pytorch_test_predictions.csv", index=False)
    (OUTPUT_DIR / "pytorch_best_config.json").write_text(json.dumps(
        {**best_config, "hidden_sizes": layer_sizes(best_config), "epochs": best_epoch,
         "val_mae": round(best_val_mae, 3)}, indent=2))
    loss_chart(history, OUTPUT_DIR / "pytorch_loss_curve.png")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    dates = test["date"] + pd.Timedelta(days=1)
    ax.plot(dates, y_test.numpy(), color="#2a78d6", linewidth=1.5, label="Actual")
    ax.plot(dates, predicted, color="#1baf7a", linewidth=1.2, label="Neural network")
    ax.set_title("Tomorrow's maximum temperature in Lahore: actual vs neural network (2025)")
    ax.set_ylabel("°C")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pytorch_actual_vs_predicted.png", dpi=120)
    plt.close(fig)

    for name in ["pytorch_test_metrics.csv", "pytorch_test_predictions.csv", "pytorch_best_config.json",
                 "pytorch_loss_curve.png", "pytorch_actual_vs_predicted.png"]:
        mlflow.log_artifact(str(OUTPUT_DIR / name))
    mlflow.pytorch.log_model(model, name="model", input_example=X_test[:5].numpy())  # the trained network itself

baseline = {"model": "Baseline (tomorrow = today)",
            **{k: round(v, 3) for k, v in scores(y_test.numpy(), test["temp_max"].values).items()}}
comparison = pd.concat([pd.read_csv(OUTPUT_DIR / "pytorch_test_metrics.csv"), pd.DataFrame([baseline])])
if (OUTPUT_DIR / "test_metrics.csv").exists():  # Random Forest results from Project 2
    comparison = pd.concat([pd.read_csv(OUTPUT_DIR / "test_metrics.csv").iloc[[0]], comparison])
print("\nTest results on 2025:")
print(comparison.to_string(index=False))
print(f"\nSaved results in {OUTPUT_DIR.name}/ and {N_TRIALS + 2} runs in MLflow. To see them: mlflow ui")
