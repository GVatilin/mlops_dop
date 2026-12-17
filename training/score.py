import mlflow
import numpy as np
import pandas as pd
from feast import FeatureStore
from sklearn.metrics import average_precision_score

from promote_model import MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME
from train_optuna import FEATURE_COLS, HISTORY_COLS, ORDER_COLS, ROOT


def online_features(store: FeatureStore, orders: pd.DataFrame) -> pd.DataFrame:
    customers = orders[["customer_id"]].drop_duplicates()
    history = store.get_online_features(
        features=[f"customer_activity_features:{name}" for name in HISTORY_COLS],
        entity_rows=customers.to_dict("records"),
    ).to_df()
    frame = orders[["customer_id", *ORDER_COLS]].join(
        history.set_index("customer_id"), on="customer_id", validate="many_to_one"
    )
    frame[HISTORY_COLS] = frame[HISTORY_COLS].fillna(0)
    return frame[FEATURE_COLS].astype("float64")


def main():
    test = pd.read_parquet(ROOT / "dvc_pipeline/data/test_fraud.parquet")
    store = FeatureStore(repo_path=str(ROOT / "feature_store"))
    X = online_features(store, test)
    np.testing.assert_allclose(
        X[HISTORY_COLS],
        test[HISTORY_COLS],
        rtol=1e-6,
        err_msg="Проверьте материализацию среза на дату разделения в Redis",
    )
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@Champion")
    probabilities = model.predict(X)
    print(f"Признаки Redis и Parquet совпадают для {len(test)} заказов")
    print(
        test[["customer_id"]]
        .assign(p_fraud=probabilities)
        .head()
        .to_string(index=False)
    )
    if test.is_fraud.nunique() == 2:
        print(
            f"PR-AUC на отложенной выборке = {average_precision_score(test.is_fraud, probabilities):.4f}"
        )


if __name__ == "__main__":
    main()
