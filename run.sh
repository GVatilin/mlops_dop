#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null; then
    if [[ ! -x .tools/bin/uv ]]; then
        python3 -m pip install --target .tools uv==0.13.17
    fi
    export PATH="$PWD/.tools/bin:$PATH"
fi

export FEAST_USAGE=False
export MLFLOW_TRACKING_URI="http://localhost:${MLFLOW_PORT:-5000}"

uv sync --locked
uv run --locked dvc repro dvc_pipeline/dvc.yaml
docker compose up -d --build --wait

cutoff=$(uv run --locked python -c 'import yaml; print(yaml.safe_load(open("dvc_pipeline/params.yaml"))["split"]["test_cutoff_date"])')
(
    cd feature_store
    uv run --locked feast apply
    uv run --locked feast materialize "${cutoff}T00:00:00+00:00" "${cutoff}T00:00:01+00:00"
)

uv run --locked python training/train_optuna.py --trials 3 --promote
uv run --locked python training/score.py
