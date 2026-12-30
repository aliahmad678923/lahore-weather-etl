# Lahore Weather

| Part | What it does | Main files |
|---|---|---|
| **Project 1: ETL + EDA** | Downloads 6 years of Lahore weather, cleans and validates it, stores it in SQLite and CSV, and explores it | `main.py`, `eda.ipynb` |
| **Project 2: ML pipeline** | Predicts tomorrow's maximum temperature with a scikit-learn Pipeline, tuned with time-series cross-validation and tested on 2025 | `train_model.py` |
| **Project 3: PyTorch + MLflow** | Predicts the same thing with a PyTorch neural network, tuned with Optuna, with every experiment tracked in MLflow | `train_pytorch.py` |

The exact versions submitted for Projects 1 and 2 are saved as the `project-1` and `project-2` tags on GitHub.

## Tools we used

| Tool | What it does here |
|---|---|
| **Python** | The language everything is written in |
| **requests** | Calls the weather API (Extract) |
| **pandas** | Cleans and reshapes the data (Transform) |
| **Pydantic** | Checks every row follows our rules (Transform) |
| **SQLite** | Stores the clean data in one file, `lahore_weather.db` (Load). The same data is also saved as `lahore_weather.csv` |
| **pydantic-settings** | Reads the API address from the `.env` file and checks it (Extract) |
| **joblib** | Saves the trained Random Forest Pipeline and loads it back (Project 2) |
| **Jupyter Notebook** | Where the analysis lives (EDA) |
| **matplotlib + seaborn** | Draw the charts in the notebook |
| **scikit-learn** | The prediction model: Pipeline, cross-validation, hyperparameter search (Project 2) |
| **PyTorch** | The neural network (Project 3) |
| **Optuna** | Tries different network settings and keeps the best (Project 3) |
| **MLflow** | Records every experiment: settings, losses, scores, charts and the trained model (Project 3) |
| **HTML + Plotly.js** | The website's page and its interactive charts (hover, zoom) |
| **Vercel** | Hosts the website for free |

The data comes from the free **Open-Meteo Historical Weather API**. No account or API key needed, so `.env` only holds the API's address.

**Live website:** https://lahore-weather-etl-eta.vercel.app/

## Setting it up

You just need **Python 3.10 or newer** installed.

1. Open a terminal inside this folder.
2. Install the libraries:

   ```
   pip install -r requirements.txt
   ```

That's it. Optional: copy `.env.example` to `.env` if you want to change the API address. Without it, the normal address is used.

To try the API in **Postman**, import `postman_collection.json` and press **Send**.

## Running it

**Step 1: run the pipeline** (needs internet, takes a few seconds):

```
python main.py
```

You should see something like:

```
Step 1: Extract
Extracted 2192 days of weather data

Step 2: Transform
Duplicate days removed: 0
Missing values found: 0
2192 of 2192 days passed validation
Rows before cleaning: 2192 | rows after: 2192

Step 3: Load
Loaded 2192 rows into lahore_weather.db (table: daily_weather)
Saved 2192 rows to lahore_weather.csv
```

**Step 2: open the analysis:**

```
jupyter notebook eda.ipynb
```

It opens in your browser. Click **Run → Run All Cells** to rerun everything. The notebook already has its results saved, so you can also just read it without running anything (GitHub shows it too).

**Step 3: train and test the model** (Project 2, takes about 40 seconds):

```
python train_model.py
```

You should see something like:

```
Rows: 2191 | train (2020-2024): 1827 | test (2025): 364
Best CV MAE: 1.24 °C
Best hyperparameters: {'n_estimators': 100, 'min_samples_split': 5, 'min_samples_leaf': 8, 'max_depth': 5}

Test results on 2025:
                      model   mae   mse  rmse    r2
     Random Forest pipeline 1.303 3.498 1.870 0.934
Baseline (tomorrow = today) 1.343 3.699 1.923 0.931
```

**Step 4: train and track the neural network** (Project 3, takes about 2 minutes):

```
python train_pytorch.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The first command trains 22 networks (our proposal's design, 20 Optuna trials and the final best model) and records each one in MLflow. It ends with:

```
Test results on 2025:
                      model   mae   mse  rmse    r2
     Random Forest pipeline 1.303 3.498 1.870 0.934
     PyTorch neural network 1.310 3.529 1.879 0.934
Baseline (tomorrow = today) 1.343 3.699 1.923 0.931
```

The second command starts the MLflow UI: open http://localhost:5000, choose **Model training** at the top left and open the experiment **lahore-temperature-pytorch** to compare all runs. Press `Ctrl+C` to stop it.

**Step 5: update and open the website:**

```
python export_data.py
python -m http.server 8000 -d website
```

The first command saves the results into `website/data.json`. The second one serves the website: open http://localhost:8000 in your browser. Press `Ctrl+C` in the terminal to stop it.

Running `main.py`, `train_model.py` or `train_pytorch.py` again is safe. They rebuild the table and rewrite the output files from scratch, so no duplicate rows. (Each run of `train_pytorch.py` adds 22 new runs in MLflow: that is MLflow keeping a history of every experiment.)

## How it works

```
Open-Meteo API  →  extract.py  →  transform.py  →  load.py  →  lahore_weather.db  →  eda.ipynb
                                                                                  →  train_model.py  →  outputs/
                                                                                  →  train_pytorch.py  →  outputs/ + MLflow
                                                                                  →  export_data.py  →  website/
```

**`extract.py`**: asks the API for Lahore's daily max/min temperature, rainfall, humidity and wind speed from 1 Jan 2020 to 31 Dec 2025, and returns the response.

**`transform.py`**: turns the response into a pandas table, then:
- gives the columns short names (`temp_max`, `temp_min`, `rainfall`, `humidity`, `wind_speed`)
- turns the date text into real dates
- removes duplicates, so there is only one row per date
- handles missing values: gaps in temperature, humidity or wind are filled from the days around them; days with no rainfall value are dropped (rain can't be guessed)
- validates every row with a Pydantic model (`WeatherDay`). A row is dropped if humidity isn't between 0 and 100, rainfall or wind speed is negative, or the low temperature is higher than the high
- adds `year`, `month` and `season` columns

Seasons follow Pakistan's calendar: Winter (Dec–Feb), Spring (Mar–Apr), Summer (May–Jun), Monsoon (Jul–Sep), Autumn (Oct–Nov).

**`load.py`**: writes the table into `lahore_weather.db` as a table called `daily_weather`, then counts the rows to confirm. It also saves the same table as `lahore_weather.csv`.

**`main.py`**: runs the three steps above in order.

**`eda.ipynb`**: reads the data back from SQLite and goes through:
1. Summary statistics
2. Yearly temperature trends
3. Monthly and monsoon rainfall patterns
4. Season comparison
5. Correlation heatmap
6. Heatwave days (a *hot day* is 40°C or more; a *heatwave day* is part of 3+ hot days in a row)

**`train_model.py`** (Project 2): predicts **tomorrow's maximum temperature** from today's weather.
- **Features:** today's max/min temperature, rainfall, humidity and wind speed, yesterday's max temperature (a lag feature), and the month and season. **Target:** the next day's max temperature. The last day is dropped because it has no "tomorrow".
- **Split:** train on 2020–2024 (1,827 days), test on 2025 (364 days). The test year is never used for training or tuning.
- **Pipeline:** `SimpleImputer` + `StandardScaler` for the numbers and `OneHotEncoder` for month and season (combined with a `ColumnTransformer`), followed by a `RandomForestRegressor`. Because everything is one Pipeline, the imputer, scaler and encoder are only ever fitted on training data, so nothing leaks from the test set.
- **Hyperparameter search:** `RandomizedSearchCV` tries 15 combinations of `n_estimators`, `max_depth`, `min_samples_split` and `min_samples_leaf`, scored by mean absolute error with `TimeSeriesSplit` (5 folds, always validating on days after the training days).
- **Evaluation:** MAE, MSE, RMSE and R² on 2025, compared with a simple baseline that says "tomorrow will be as hot as today". The residuals (actual minus predicted) show where the model misses.
- **Outputs** (in `outputs/`, overwritten on every run): `test_metrics.csv`, `test_predictions.csv`, `cv_results.csv`, the charts `actual_vs_predicted.png` and `residuals.png`, and the trained Pipeline `random_forest.joblib`. The script loads the saved model back and checks it gives the same predictions.

**`train_pytorch.py`** (Project 3): predicts the same thing with a **PyTorch neural network**, using the same features as Project 2 so the results can be compared.
- **Split:** train on 2020–2023, **validate on 2024** (for early stopping and choosing settings), test on 2025. The scaler and encoder are fitted on the training years only.
- **Network (`MLP`):** inputs → hidden layers (each `Linear` + `ReLU` + `Dropout`) → 1 output. Our proposal's design is 2 hidden layers of 64 and 32 neurons.
- **Training:** mini-batches from a `DataLoader`, forward pass, `MSELoss`, backpropagation and an optimizer step. After every epoch the network is checked on 2024 in `model.eval()` mode (dropout off, inside `torch.no_grad()`), and training goes back to `model.train()` mode. **Early stopping** ends training when the validation loss hasn't improved for 10 epochs and keeps the best epoch's weights.
- **Tuning with Optuna:** 20 trials searching the number of hidden layers (1–3), neurons (32/64/128), dropout (0–0.3), learning rate (0.0001–0.01), batch size (16/32/64) and optimizer (Adam, AdamW, RMSprop). Each trial is scored by its validation MAE on 2024.
- **Final model:** the best settings are retrained on 2020–2024 (the same years the Random Forest learned from) for the best number of epochs, then tested **once** on 2025.
- **MLflow** records every run in `mlflow.db`: the settings (parameters), the training and validation loss for every epoch, MAE/RMSE/R², a loss-curve chart, and for the final run the test scores, the actual-vs-predicted chart, the results files, the **trained model** itself (`mlflow.pytorch.log_model`) and the **fitted scaler/encoder** (`pytorch_preprocess.joblib`), which the model needs to predict from raw weather data.
- **Same numbers every time:** a fixed random seed (42) for the weights, the batch order and Optuna.
- **Outputs** (in `outputs/`, overwritten on every run): `pytorch_test_metrics.csv`, `pytorch_test_predictions.csv`, `pytorch_best_config.json`, `pytorch_preprocess.joblib`, `pytorch_loss_curve.png` (training and validation loss of the best settings during tuning) and `pytorch_actual_vs_predicted.png`.

**`export_data.py`**: reads `lahore_weather.db`, does the same calculations as the notebook (yearly averages, monthly rain, seasons, correlation, heatwave days) and saves the results into `website/data.json`, together with the model's results from `outputs/`. All the maths stays in Python.

**`website/index.html`**: the website. It loads `data.json` and draws it: summary cards, seven tabs with interactive charts (hover for exact values, drag to zoom, double-click to zoom out, click a legend item to hide it), a year picker for the heatwave chart, a table of the data and both models' predictions. It never calls the weather API, so it keeps working even if Open-Meteo is down.

## Deploying the website

The website is just two files (`index.html` and `data.json`), so Vercel hosts it as a plain static site. `vercel.json` tells Vercel exactly that: use no framework and serve the `website/` folder. Without it, Vercel sees `main.py` and wrongly treats the whole repo as a Python web server.

Vercel is connected to this GitHub repo, so every push to `main` publishes a new version automatically. So to update the live site: run `python main.py`, `python train_model.py`, `python train_pytorch.py` and `python export_data.py`, then commit and push.

## Project files

```
lahore-weather-etl/
├── extract.py          Step 1: get the data from the API
├── transform.py        Step 2: clean + validate
├── load.py             Step 3: save into SQLite and CSV
├── main.py             Runs steps 1–3
├── eda.ipynb           The analysis
├── train_model.py      Project 2: trains and tests the Random Forest model
├── train_pytorch.py    Project 3: trains, tunes and tracks the neural network
├── outputs/            The models' results (created by the two scripts above)
├── export_data.py      Saves the results for the website
├── website/
│   ├── index.html      The website
│   └── data.json       The website's data (created by export_data.py)
├── vercel.json         Tells Vercel to serve the website folder
├── lahore_weather.db   The database (created by main.py)
├── lahore_weather.csv  The same data as a CSV file (created by main.py)
├── .env.example        Example settings file (copy it to .env)
├── postman_collection.json  The API request, ready to import into Postman
└── requirements.txt    Libraries to install
```

`mlflow.db` and `mlruns/` (MLflow's records) are created on your own laptop when you run `train_pytorch.py`. They are not in the repo because they contain your computer's file paths.

## If something goes wrong

- **`pip` or `python` not found**: try `py -m pip install -r requirements.txt` and `py main.py` (Windows).
- **Connection error when running `main.py`**: check your internet. The API needs to be reachable.
- **Notebook or `train_model.py` says `no such table: daily_weather`**: run `python main.py` first so the database exists.
- **`No module named 'sklearn'` / `'torch'` / `'mlflow'` / `'optuna'`**: run `pip install -r requirements.txt` again; these were added for Projects 2 and 3. PyTorch is a large download.
- **MLflow UI shows no runs**: run `mlflow ui --backend-store-uri sqlite:///mlflow.db` from inside this folder (where `mlflow.db` is), and pick **Model training** at the top left.
- **Website is blank when you double-click `index.html`**: browsers block it from loading `data.json` that way. Use `python -m http.server 8000 -d website` and open http://localhost:8000 instead.


## Team

| Name | What they did |
|---|---|
| Ali Ahmad | Built the first version of all three projects |
| Touraish Rizwan | Improved Project 3; added the CSV, .env, saved model and residuals |
| HIS NAME | Improved Project 1 |
