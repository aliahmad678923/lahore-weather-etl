"""Project 3: predict tomorrow's maximum temperature in Lahore with a PyTorch neural network.

Steps:
    1. Load the data and split it by year
    2. Define the neural network and how it is trained
    3. Try our proposal's design, then let Optuna try 20 other settings
    4. Retrain the best settings and test them once on 2025
    5. Save the results in outputs/ and MLflow

Run it after main.py:     python train_pytorch.py
Then look at the runs:    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import copy
import json
import os
import sqlite3
from pathlib import Path

os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"  # keep the terminal output short

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts as files instead of opening a window
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from matplotlib.ticker import LogLocator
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
SEED = 42          # same seed every time, so every run gives the same numbers
N_TRIALS = 20      # how many settings Optuna tries
MAX_EPOCHS = 100
PATIENCE = 10      # early stopping: stop if validation loss hasn't improved for 10 epochs

# Same features as Project 2, so the results can be compared fairly
NUMERIC_FEATURES = ["temp_max", "temp_min", "rainfall", "humidity", "wind_speed", "temp_max_yesterday"]
CATEGORICAL_FEATURES = ["month", "season"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "temp_max_tomorrow"

OPTIMIZERS = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW, "RMSprop": torch.optim.RMSprop}

# The design from our proposal: 2 hidden layers (64 -> 32)
PROPOSAL_DESIGN = {"hidden_layers": 2, "neurons": 64, "dropout": 0.0,
                   "learning_rate": 0.001, "batch_size": 32, "optimizer": "Adam"}


# ================================================================== STEP 1: DATA
def load_data():
    """Read the clean data from SQLite and add the lag feature and the target."""
    connection = sqlite3.connect(DATABASE_FILE)
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME} ORDER BY date", connection, parse_dates=["date"])
    connection.close()
    df["temp_max_yesterday"] = df["temp_max"].shift(1)  # lag feature: the day before
    df[TARGET] = df["temp_max"].shift(-1)               # target: the day after
    return df.dropna(subset=[TARGET])  # the last day has no "tomorrow"


def make_preprocess():
    """Scale the numbers and turn month/season into 0/1 columns."""
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categories = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("numbers", numbers, NUMERIC_FEATURES),
        ("categories", categories, CATEGORICAL_FEATURES),
    ])


def to_tensor(values):
    return torch.tensor(np.asarray(values), dtype=torch.float32)


# ================================================================== STEP 2: NEURAL NETWORK
def layer_sizes(config):
    """Each hidden layer has half the neurons of the one before, e.g. 2 layers from 64 -> [64, 32]."""
    return [config["neurons"] // (2 ** i) for i in range(config["hidden_layers"])]


class MLP(nn.Module):
    """Inputs -> hidden layers (Linear + ReLU + Dropout) -> 1 output (tomorrow's temperature)."""

    def __init__(self, n_inputs, hidden_sizes, dropout):
        super().__init__()
        layers = []
        size_in = n_inputs
        for size in hidden_sizes:
            layers += [nn.Linear(size_in, size), nn.ReLU(), nn.Dropout(dropout)]
            size_in = size
        layers.append(nn.Linear(size_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


def build_model(config, X, y):
    """Create a new, untrained network and its optimizer."""
    torch.manual_seed(SEED)
    model = MLP(X.shape[1], layer_sizes(config), config["dropout"])
    model.net[-1].bias.data.fill_(float(y.mean()))  # start predictions at the average temperature
    optimizer = OPTIMIZERS[config["optimizer"]](model.parameters(), lr=config["learning_rate"])
    return model, optimizer


def make_batches(config, X, y):
    """Split the training data into shuffled mini-batches."""
    return DataLoader(TensorDataset(X, y), batch_size=config["batch_size"], shuffle=True,
                      generator=torch.Generator().manual_seed(SEED))


def train_one_epoch(model, optimizer, batches):
    """Show the network all the training data once. Returns the average training loss."""
    loss_fn = nn.MSELoss()
    model.train()  # training mode: dropout on
    total = 0.0
    for X_batch, y_batch in batches:
        optimizer.zero_grad()
        loss = loss_fn(model(X_batch), y_batch)  # forward pass: predict and measure the error
        loss.backward()                          # backpropagation: find how to reduce the error
        optimizer.step()                         # update the weights
        total += loss.item() * len(X_batch)
    return total / len(batches.dataset)


def predict(model, X):
    model.eval()            # evaluation mode: dropout off
    with torch.no_grad():   # no gradients needed when only predicting
        return model(X).numpy()


def scores(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"mae": mean_absolute_error(actual, predicted), "mse": mse,
            "rmse": float(np.sqrt(mse)), "r2": r2_score(actual, predicted)}


def train_with_early_stopping(config, X, y, X_val, y_val):
    """Train until the validation loss stops improving, then go back to the best epoch."""
    model, optimizer = build_model(config, X, y)
    batches = make_batches(config, X, y)
    train_losses, val_losses = [], []
    best_loss, best_epoch, best_weights = float("inf"), 0, None

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, optimizer, batches)
        val_loss = float(np.mean((predict(model, X_val) - y_val.numpy()) ** 2))
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

        if val_loss < best_loss:  # new best: remember these weights
            best_loss, best_epoch, best_weights = val_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_weights)
    return model, best_epoch, train_losses, val_losses


# ================================================================== CHARTS
def loss_chart(train_losses, val_losses, best_epoch, path):
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_losses, label="Training loss (2020-2023)", color="#2a78d6")
    ax.plot(epochs, val_losses, label="Validation loss (2024)", color="#eb6834")
    ax.axvline(best_epoch, label=f"Best epoch ({best_epoch})", color="#898781", linestyle="--", linewidth=1)
    ax.set_yscale("log")  # the first epochs are much higher than the rest
    ax.yaxis.set_major_locator(LogLocator(subs=[1, 2, 5]))  # label 2, 5, 10, 20...
    ax.yaxis.set_major_formatter("{x:g}")
    ax.minorticks_off()
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (°C², log scale)")
    ax.set_title("Loss per epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def prediction_chart(dates, actual, predicted, path):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates, actual, color="#2a78d6", linewidth=1.5, label="Actual")
    ax.plot(dates, predicted, color="#1baf7a", linewidth=1.2, label="Neural network")
    ax.set_title("Tomorrow's maximum temperature in Lahore: actual vs neural network (2025)")
    ax.set_ylabel("°C")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ================================================================== RUN STEP 1: load and split by year
OUTPUT_DIR.mkdir(exist_ok=True)
mlflow.set_tracking_uri(f"sqlite:///{(HERE / 'mlflow.db').as_posix()}")
mlflow.set_experiment("lahore-temperature-pytorch")
optuna.logging.set_verbosity(optuna.logging.WARNING)

df = load_data()
year = df["date"].dt.year
train = df[year <= 2023]        # 2020-2023: train while tuning
val = df[year == 2024]          # 2024: early stopping and choosing the best settings
train_and_val = df[year <= 2024]  # 2020-2024: train the final model
test = df[year == 2025]         # 2025: used once, at the very end
print(f"Rows: train 2020-2023: {len(train)} | validation 2024: {len(val)} | test 2025: {len(test)}")

preprocess = make_preprocess()
X_train = to_tensor(preprocess.fit_transform(train[FEATURES]))  # fitted on 2020-2023 only (no leakage)
X_val = to_tensor(preprocess.transform(val[FEATURES]))
y_train, y_val = to_tensor(train[TARGET]), to_tensor(val[TARGET])


# ================================================================== RUN STEP 3: try different settings
experiments = []  # one entry for every network we try


def try_settings(config, run_name, stage):
    """Train one network, score it on 2024 and record everything as one MLflow run."""
    with mlflow.start_run(run_name=run_name):
        model, best_epoch, train_losses, val_losses = train_with_early_stopping(config, X_train, y_train, X_val, y_val)
        val_scores = scores(y_val.numpy(), predict(model, X_val))

        mlflow.set_tag("stage", stage)
        mlflow.log_params({**config, "hidden_sizes": str(layer_sizes(config)), "max_epochs": MAX_EPOCHS,
                           "patience": PATIENCE, "trained_on": "2020-2023",
                           "epochs_run": len(train_losses), "best_epoch": best_epoch})
        mlflow.log_metrics({f"val_{name}": value for name, value in val_scores.items()})

        chart = OUTPUT_DIR / f"{run_name}_loss.png"
        loss_chart(train_losses, val_losses, best_epoch, chart)
        mlflow.log_artifact(str(chart))
        chart.unlink()  # the chart is stored in MLflow, so the local copy is not needed

    print(f"  {run_name:<16} validation MAE {val_scores['mae']:.3f} °C   best epoch {best_epoch}")
    experiments.append({"config": config, "val_mae": val_scores["mae"], "best_epoch": best_epoch,
                        "train_losses": train_losses, "val_losses": val_losses})
    return val_scores["mae"]


def objective(trial):
    """Optuna calls this once per trial: it picks settings and gets back the validation MAE."""
    config = {
        "hidden_layers": trial.suggest_int("hidden_layers", 1, 3),
        "neurons": trial.suggest_categorical("neurons", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "optimizer": trial.suggest_categorical("optimizer", list(OPTIMIZERS)),
    }
    return try_settings(config, f"optuna-trial-{trial.number:02d}", stage="tuning")


print("\n1) The design from our proposal")
try_settings(PROPOSAL_DESIGN, "proposal-design", stage="baseline")

print(f"\n2) Optuna tuning: {N_TRIALS} trials, each one is an MLflow run")
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=N_TRIALS)

best = min(experiments, key=lambda experiment: experiment["val_mae"])  # lowest error on 2024 wins
config = best["config"]
print(f"\n3) Best settings (validation MAE {best['val_mae']:.3f} °C, best epoch {best['best_epoch']}): "
      f"hidden layers {layer_sizes(config)}, {config['optimizer']}, learning rate {config['learning_rate']:.5f}, "
      f"batch size {config['batch_size']}, dropout {config['dropout']:.2f}")


# ================================================================== RUN STEP 4 + 5: final model, tested once on 2025
print("   Retraining them on 2020-2024 and testing once on 2025...")
final_preprocess = make_preprocess()
X_final = to_tensor(final_preprocess.fit_transform(train_and_val[FEATURES]))  # fitted on 2020-2024 only
X_test = to_tensor(final_preprocess.transform(test[FEATURES]))
y_final, y_test = to_tensor(train_and_val[TARGET]), to_tensor(test[TARGET])

with mlflow.start_run(run_name="best-model"):
    # Train for the number of epochs that worked best during tuning
    model, optimizer = build_model(config, X_final, y_final)
    batches = make_batches(config, X_final, y_final)
    for epoch in range(1, best["best_epoch"] + 1):
        mlflow.log_metric("train_loss", train_one_epoch(model, optimizer, batches), step=epoch)

    predicted = predict(model, X_test)
    test_scores = scores(y_test.numpy(), predicted)

    mlflow.set_tag("stage", "final")
    mlflow.log_params({**config, "hidden_sizes": str(layer_sizes(config)), "epochs": best["best_epoch"],
                       "trained_on": "2020-2024"})
    mlflow.log_metric("val_mae", best["val_mae"])  # from choosing the settings on 2024
    mlflow.log_metrics({f"test_{name}": value for name, value in test_scores.items()})

    # Save the results in outputs/ (overwritten on every run)
    metrics_table = pd.DataFrame([{"model": "PyTorch neural network",
                                   **{name: round(value, 3) for name, value in test_scores.items()}}])
    metrics_table.to_csv(OUTPUT_DIR / "pytorch_test_metrics.csv", index=False)

    predicted_dates = test["date"] + pd.Timedelta(days=1)  # the day being predicted
    pd.DataFrame({
        "date": predicted_dates.dt.strftime("%Y-%m-%d"),
        "actual_temp_max": test[TARGET].values,
        "predicted_temp_max": predicted.round(1),
    }).to_csv(OUTPUT_DIR / "pytorch_test_predictions.csv", index=False)

    best_config = {**config, "hidden_sizes": layer_sizes(config), "epochs": best["best_epoch"],
                   "val_mae": round(best["val_mae"], 3)}
    (OUTPUT_DIR / "pytorch_best_config.json").write_text(json.dumps(best_config, indent=2))

    # Loss chart of the best settings while tuning, when there was a validation year to check on
    loss_chart(best["train_losses"], best["val_losses"], best["best_epoch"], OUTPUT_DIR / "pytorch_loss_curve.png")
    prediction_chart(predicted_dates, y_test.numpy(), predicted, OUTPUT_DIR / "pytorch_actual_vs_predicted.png")

    # The network only understands scaled numbers, so save the scaler/encoder together with it
    joblib.dump(final_preprocess, OUTPUT_DIR / "pytorch_preprocess.joblib")

    for name in ["pytorch_test_metrics.csv", "pytorch_test_predictions.csv", "pytorch_best_config.json",
                 "pytorch_loss_curve.png", "pytorch_actual_vs_predicted.png", "pytorch_preprocess.joblib"]:
        mlflow.log_artifact(str(OUTPUT_DIR / name))
    mlflow.pytorch.log_model(model, name="model", input_example=X_test[:5].numpy())  # the trained network itself


# ================================================================== COMPARE WITH PROJECT 2 AND THE BASELINE
baseline_scores = scores(y_test.numpy(), test["temp_max"].values)  # naive guess: tomorrow = today
baseline = pd.DataFrame([{"model": "Baseline (tomorrow = today)",
                          **{name: round(value, 3) for name, value in baseline_scores.items()}}])
tables = [metrics_table, baseline]
if (OUTPUT_DIR / "test_metrics.csv").exists():
    tables.insert(0, pd.read_csv(OUTPUT_DIR / "test_metrics.csv").iloc[[0]])  # Random Forest from Project 2
print("\nTest results on 2025:")
print(pd.concat(tables).to_string(index=False))
print(f"\nSaved results in {OUTPUT_DIR.name}/ and {N_TRIALS + 2} runs in MLflow.")
print("To see them: mlflow ui --backend-store-uri sqlite:///mlflow.db")
