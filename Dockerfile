FROM ghcr.io/mlflow/mlflow:v3.18.2

RUN pip install --no-cache-dir psycopg2-binary boto3 cryptography
