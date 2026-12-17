"""
Кастомная обертка Custom PyFunc для скоринга антифрода.
HW07: Custom PyFunc.

Вход — DataFrame с признаками модели. Online-обогащение через Feast
делает serving-клиент (`get_online_features`), затем вызывает predict.
"""

import mlflow.pyfunc
import pandas as pd
from catboost import CatBoostClassifier


class FraudPyFuncModel(mlflow.pyfunc.PythonModel):
    """Custom PyFunc: загружает CatBoost и возвращает P(fraud)."""

    def load_context(self, context):
        self.model = CatBoostClassifier()
        self.model.load_model(context.artifacts["catboost_model"])

    def predict(self, context, model_input: pd.DataFrame):
        return self.model.predict_proba(model_input)[:, 1]
