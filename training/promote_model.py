"""
Скрипт регистрации модели в MLflow Model Registry и присвоения алиаса Champion.
HW07: Model Registry Promotion.
"""

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"


def promote_to_champion(run_id: str):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"runs:/{run_id}/model"
    version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client = MlflowClient()
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME, "Champion", version.version
    )
    print(
        f"{REGISTERED_MODEL_NAME}@Champion → версия {version.version}, run_id={run_id}"
    )
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="ID родительского запуска Optuna")
    promote_to_champion(parser.parse_args().run_id)
