"""
Скрипт оптимизации гиперпараметров через Optuna с логированием в MLflow.
HW07: Optuna + MLflow Nested Runs.
"""

import argparse
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from pyfunc_model import FraudPyFuncModel

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
ROOT = Path(__file__).resolve().parents[1]
SEED = 42

ORDER_COLS = [
    "total_items_count",
    "total_products_price",
    "total_freight_value",
    "freight_ratio",
    "total_payment_value",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "has_boleto",
    "order_hour",
    "order_dayofweek",
]
HISTORY_COLS = [
    "prior_orders_last_7d",
    "avg_payment_value",
    "max_installments_hist",
    "credit_card_ratio",
]
FEATURE_COLS = ORDER_COLS + HISTORY_COLS


def load_data():
    path = ROOT / "dvc_pipeline/data/train_fraud.parquet"
    if not path.exists():
        raise FileNotFoundError(
            "Подготовьте данные командой uv run dvc repro dvc_pipeline/dvc.yaml"
        )
    return pd.read_parquet(path)


def log_pyfunc(model, X):
    example = X.head(5)
    signature = infer_signature(example, model.predict_proba(example)[:, 1])
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "fraud.cbm"
        model.save_model(str(path))
        mlflow.pyfunc.log_model(
            name="model",
            python_model=FraudPyFuncModel(),
            artifacts={"catboost_model": str(path)},
            code_paths=[str(Path(__file__).with_name("pyfunc_model.py"))],
            signature=signature,
            input_example=example,
            pip_requirements=[
                f"{pkg}=={version(pkg)}"
                for pkg in ("mlflow", "catboost", "numpy", "pandas")
            ],
        )


def run_hpo_study(n_trials: int = 5) -> str:
    if n_trials < 1:
        raise ValueError("Нужен хотя бы один trial")
    df = load_data()
    X = df[FEATURE_COLS].astype("float64")
    y = df["is_fraud"]
    if not y.isin([0, 1]).all() or min((y == 0).sum(), (y == 1).sum()) < 3:
        raise ValueError(
            "Для трёх фолдов нужно минимум три примера каждого класса 0 и 1"
        )

    fixed = dict(
        iterations=20 if os.getenv("HPO_FAST") == "1" else 300,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        if "source" in df.attrs:
            mlflow.set_tag("data_source", df.attrs["source"])
            lock = ROOT / "dvc_pipeline/dvc.lock"
            if lock.is_file():
                mlflow.log_artifact(str(lock))
        weight = float((y == 0).sum() / (y == 1).sum())
        mlflow.log_params(
            {
                "n_trials": n_trials,
                "n_splits": cv.n_splits,
                "scale_pos_weight": weight,
                "iterations": fixed["iterations"],
                "random_seed": SEED,
            }
        )

        def objective(trial: optuna.Trial) -> float:
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.2, log=True
                ),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                scores = []
                for fold, (train, val) in enumerate(cv.split(X, y)):
                    y_train = y.iloc[train]
                    fold_weight = float((y_train == 0).sum() / (y_train == 1).sum())
                    model = CatBoostClassifier(
                        **fixed, **params, scale_pos_weight=fold_weight
                    )
                    model.fit(X.iloc[train], y_train)
                    proba = model.predict_proba(X.iloc[val])[:, 1]
                    score = average_precision_score(y.iloc[val], proba)
                    mlflow.log_metric("fold_pr_auc", score, step=fold)
                    scores.append(score)
                mean_pr_auc = float(np.mean(scores))
                mlflow.log_metric("val_pr_auc", mean_pr_auc)
                return mean_pr_auc

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
        )
        study.optimize(objective, n_trials=n_trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)

        best_model = CatBoostClassifier(
            **fixed, **study.best_params, scale_pos_weight=weight
        )
        best_model.fit(X, y)
        log_pyfunc(best_model, X)
        print(
            f"Лучший trial {study.best_trial.number}, PR-AUC = {study.best_value:.4f}"
        )
        print(f"RUN_ID={parent_run.info.run_id}")
        return parent_run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument(
        "--promote", action="store_true", help="Назначить новую модель Champion"
    )
    args = parser.parse_args()
    run_id = run_hpo_study(args.trials)
    if args.promote:
        from promote_model import promote_to_champion

        promote_to_champion(run_id)
