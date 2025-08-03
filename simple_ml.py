import mlflow
import argparse
import os
import time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score


def load_data():
    URL = "http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    try:
        df = pd.read_csv(URL, sep=";")
        return df
    except Exception as e:
        raise e


def eval_model(actual, pred):
    rmse = root_mean_squared_error(actual, pred)
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


def main(alpha, l1_ratio):
    # Set tracking and experiment (outside run context)
    #mlflow.set_tracking_uri("http://0.0.0.0:5001/")
    #mlflow.set_experiment("ML-Experiment-V2")

    df = load_data()
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Logging directly — no start_run!
    mlflow.log_param('alpha', alpha)
    mlflow.log_param('l1_ratio', l1_ratio)

    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse, mae, r2 = eval_model(y_test, y_pred)
    mlflow.log_metric('rmse', rmse)
    mlflow.log_metric('mae', mae)
    mlflow.log_metric('r2_score', r2)

    input_example = pd.DataFrame(X_train[:10])
    mlflow.sklearn.log_model(model, name="Trained_ElasticNet_Model", input_example=input_example)

    os.makedirs("dummy", exist_ok=True)
    with open("dummy/example.txt", "wt") as f:
        f.write(f"Artifact created at {time.asctime()}")
    mlflow.log_artifacts("dummy")


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--alpha', '-a', type=float, default=0.2)
    args.add_argument('--l1_ratio', '-l1', type=float, default=0.3)

    parsed_args = args.parse_args()
    main(parsed_args.alpha, parsed_args.l1_ratio)
