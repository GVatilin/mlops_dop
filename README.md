# HW07 OlistGuard

Модель CatBoost оценивает вероятность мошенничества по данным заказа и истории покупателя. DVC готовит данные, Feast хранит признаки, Optuna подбирает параметры модели, а MLflow сохраняет результаты и версии модели.

## Запуск

Запустите Docker с Compose и выполните в папке проекта

```bash
bash run.sh
```

Скрипт подготовит данные, запустит сервисы и загрузит признаки в Redis. Затем он обучит модель, зарегистрирует новую версию в MLflow, назначит ей алиас Champion и проверит прогнозы на тестовой выборке.

Проект использует Python 3.11. Версии зависимостей указаны в uv.lock. Если uv отсутствует в PATH, скрипт установит его в папку .tools через pip для Python 3.

В [MLflow](http://localhost:5000) откройте эксперимент olistguard_fraud_hpo и модель OlistGuard_FraudClassifier. Если порт 5000 занят, запустите `MLFLOW_PORT=5050 bash run.sh`.

Артефакты хранятся в [MinIO](http://localhost:9001). Логин для локального входа minio_admin, пароль minio_password. API MinIO доступен на порту 9000. PostgreSQL хранит метаданные MLflow на порту 5432, Redis обслуживает Feast на порту 6379.

Чтобы остановить сервисы, выполните `docker compose down`. Данные PostgreSQL и MinIO останутся в томах Docker.

## Данные

В исходном архиве нет папки common и датасета Olist. По умолчанию генератор создаёт 3 000 синтетических заказов с фиксированным значением seed. Такие запуски получают в MLflow тег data_source=synthetic.

Для работы со своими данными положите в dvc_pipeline/input/ файл orders.parquet или два файла train_fraud.parquet и test_fraud.parquet. В каждой записи нужны идентификатор customer_id, время заказа order_purchase_timestamp или event_timestamp, метка is_fraud со значением 0 или 1 и признаки из списка ORDER_COLS в training/train_optuna.py. Час и день недели скрипт вычисляет по времени заказа.

Скрипт заново делит данные по дате из dvc_pipeline/params.yaml. При обучении для каждого заказа учитывается история только за предыдущие дни. Для тестовой выборки и Redis используется один срез на начало 1 января 2018 года. У новых покупателей все признаки истории равны нулю.

## Запуск по этапам

Если скрипт установил uv локально, сначала выполните `export PATH="$PWD/.tools/bin:$PATH"`. В примере используется дата разделения по умолчанию.

```bash
uv sync --locked
uv run dvc repro dvc_pipeline/dvc.yaml
docker compose up -d --build --wait
(
  cd feature_store
  uv run feast apply
  uv run feast materialize 2018-01-01T00:00:00+00:00 2018-01-01T00:00:01+00:00
)
uv run python training/train_optuna.py --trials 3 --promote
uv run python training/score.py
```

DVC работает в режиме no_scm. Контрольные суммы трёх файлов Parquet записаны в dvc_pipeline/dvc.lock. Чтобы сохранить версию данных в локальном MinIO, выполните

```bash
AWS_ACCESS_KEY_ID=minio_admin AWS_SECRET_ACCESS_KEY=minio_password uv run dvc push -r minio
```

Для каждого набора параметров depth, learning_rate и l2_leaf_reg Optuna создаёт дочерний запуск MLflow. В нём сохраняются оценки PR-AUC на трёх фолдах и их среднее val_pr_auc. Для расчёта используется average_precision_score. Родительский запуск сохраняет лучшие параметры и модель PyFunc с файлом CatBoost.

Для ручной регистрации запустите обучение без флага --promote. Затем выполните `uv run python training/promote_model.py <RUN_ID>`, подставив идентификатор родительского запуска.

Скрипт training/score.py получает четыре признака из Redis через get_online_features, сверяет их с Parquet и передаёт вместе с признаками заказа в модель с алиасом Champion. Модель возвращает вероятность класса 1.

Исходные тесты запускаются командой `uv run pytest tests/ -v`.
