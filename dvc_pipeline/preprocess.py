from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BASE = Path(__file__).resolve().parent


def demo_orders(seed: int, n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    time = pd.Timestamp("2017-11-01", tz="UTC") + pd.to_timedelta(
        rng.integers(0, 75 * 86400, n), unit="s"
    )
    items = rng.poisson(0.7, n) + 1
    price = np.round(rng.lognormal(4.1, 0.85, n) * items, 2)
    freight = np.round(rng.uniform(5, 35, n) * items, 2)
    card = rng.binomial(1, 0.75, n)
    installments = np.where(card, rng.integers(1, 13, n), 1)
    voucher = rng.binomial(1, 0.12, n)
    logit = (
        -5.3 + 2.4 * (price > 350) + 2.0 * (time.hour < 5) + 1.6 * (installments > 9)
    )
    return pd.DataFrame(
        {
            "customer_id": [f"customer_{i:04d}" for i in rng.integers(0, 300, n)],
            "order_purchase_timestamp": time,
            "total_items_count": items,
            "total_products_price": price,
            "total_freight_value": freight,
            "freight_ratio": freight / price,
            "total_payment_value": price + freight,
            "max_installments": installments,
            "payment_sequential_count": 1 + voucher,
            "has_credit_card": card,
            "has_voucher": voucher,
            "has_boleto": 1 - card,
            "is_fraud": rng.binomial(1, 1 / (1 + np.exp(-logit))),
        }
    )


def read_orders(source: Path, seed: int) -> pd.DataFrame:
    files = sorted(source.glob("*.parquet"))
    if not files:
        print("Используются синтетические заказы (демонстрация)")
        orders = demo_orders(seed)
        orders.attrs["source"] = "synthetic"
        return orders
    if {p.name for p in files} not in (
        {"orders.parquet"},
        {"train_fraud.parquet", "test_fraud.parquet"},
    ):
        raise ValueError(
            "Ожидается orders.parquet или пара train_fraud.parquet и test_fraud.parquet"
        )
    orders = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    orders.attrs["source"] = ", ".join(p.name for p in files)
    return orders


def customer_history(train: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    keys = ["customer_id", "event_timestamp"]
    daily = train.groupby(keys).agg(
        orders=("total_payment_value", "size"),
        paid=("total_payment_value", "sum"),
        cards=("has_credit_card", "sum"),
        installments=("max_installments", "max"),
    )
    latest = pd.MultiIndex.from_product(
        [train.customer_id.unique(), [cutoff]], names=keys
    )
    daily = daily.reindex(daily.index.union(latest), fill_value=0).sort_index()
    by_customer = daily.groupby(level="customer_id")
    prior = by_customer.cumsum() - daily
    count = prior.orders.replace(0, np.nan)
    history = pd.DataFrame(index=daily.index)
    history["prior_orders_last_7d"] = (
        daily.reset_index()
        .groupby("customer_id")
        .rolling("7D", on="event_timestamp", closed="left")["orders"]
        .sum()
        .fillna(0)
        .astype("int64")
    )
    history["avg_payment_value"] = (prior.paid / count).fillna(0).astype("float32")
    history["max_installments_hist"] = (
        by_customer.installments.cummax()
        .groupby(level="customer_id")
        .shift(fill_value=0)
        .astype("int64")
    )
    history["credit_card_ratio"] = (prior.cards / count).fillna(0).astype("float32")
    history = history.reset_index()
    history["created_timestamp"] = history["event_timestamp"]
    return history


def prepare(orders: pd.DataFrame, cutoff: pd.Timestamp):
    orders = orders.copy()
    if "order_purchase_timestamp" not in orders:
        orders = orders.rename(columns={"event_timestamp": "order_purchase_timestamp"})
    times = pd.to_datetime(orders["order_purchase_timestamp"], utc=True)
    if times.isna().any() or orders.customer_id.isna().any():
        raise ValueError("Нужны customer_id и время каждого заказа")
    orders["order_purchase_timestamp"] = times
    orders["customer_id"] = orders.customer_id.astype(str)
    orders["order_hour"] = times.dt.hour
    orders["order_dayofweek"] = times.dt.dayofweek
    orders["event_timestamp"] = times.dt.normalize().clip(upper=cutoff)
    mask = times < cutoff
    if mask.all() or not mask.any():
        raise ValueError("Дата разделения должна оставлять заказы в обеих выборках")

    history = customer_history(orders[mask], cutoff)
    features = history.drop(columns="created_timestamp").set_index(
        ["customer_id", "event_timestamp"]
    )
    enriched = orders.drop(columns=features.columns, errors="ignore").join(
        features, on=["customer_id", "event_timestamp"], validate="many_to_one"
    )
    enriched[features.columns] = enriched[features.columns].fillna(0)
    return enriched[mask], enriched[~mask], history


def main():
    params = yaml.safe_load((BASE / "params.yaml").read_text())["split"]
    orders = read_orders(BASE / "input", params["random_seed"])
    cutoff = pd.Timestamp(params["test_cutoff_date"], tz="UTC")
    train, test, history = prepare(orders, cutoff)
    out = BASE / "data"
    feast = BASE.parent / "feature_store/data"
    out.mkdir(exist_ok=True)
    feast.mkdir(exist_ok=True)
    train.attrs["source"] = orders.attrs["source"]
    train.to_parquet(out / "train_fraud.parquet", index=False)
    test.to_parquet(out / "test_fraud.parquet", index=False)
    history.to_parquet(feast / "customer_features.parquet", index=False)
    print(f"Train: {len(train)}, test: {len(test)}, срезов Feast: {len(history)}")


if __name__ == "__main__":
    main()
