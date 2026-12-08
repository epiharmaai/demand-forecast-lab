"""One-day-ahead demand forecasting with split-conformal intervals."""

import argparse
import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

LAGS = (1, 7, 14)
START = date(2022, 1, 3)


def simulate(n=1120, seed=17, drift=False):
    """Generate orders and the promotion plan known before each target day."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    promo = rng.random(n) < 0.19
    latent = np.zeros(n)
    shocks = rng.normal(0, 3, n)
    for i in range(1, n):
        latent[i] = 0.6 * latent[i - 1] + shocks[i]
    lift = np.where((t >= n - 140) & drift, 7, 27)
    mean = (
        50 + 0.025 * t + 10 * np.sin(2 * np.pi * t / 365.25)
        + 13 * (t % 7 >= 5) + lift * promo + latent
    )
    orders = rng.poisson(np.maximum(mean, 1))
    return orders, promo


def features(history, day, promotion):
    """Use actuals through day-1; today's calendar and promotion are known."""
    if day < max(LAGS) or len(history) < day:
        raise ValueError("Insufficient order history")
    return [
        day, day % 7, np.sin(2 * np.pi * day / 365.25),
        np.cos(2 * np.pi * day / 365.25), int(promotion),
        *(history[day - lag] for lag in LAGS),
        np.mean(history[day - 7:day]),
    ]


def conformal_radius(errors, coverage=0.90):
    values = np.sort(np.asarray(errors))
    if not len(values) or not 0 < coverage < 1:
        raise ValueError("Nonempty calibration errors and coverage in (0,1) required")
    rank = int(np.ceil((len(values) + 1) * coverage))
    if rank > len(values):
        raise ValueError("Not enough calibration samples for this coverage")
    return float(values[rank - 1])


def summarize(actual, baseline, model, radius):
    lo = np.maximum(0, model - radius)
    hi = model + radius
    return {
        "days": int(len(actual)),
        "baseline_mae": float(np.mean(np.abs(actual - baseline))),
        "model_mae": float(np.mean(np.abs(actual - model))),
        "model_bias": float(np.mean(model - actual)),
        "interval_coverage": float(np.mean((lo <= actual) & (actual <= hi))),
        "average_interval_width": float(np.mean(hi - lo)),
    }


def backtest(drift=False):
    orders, promo = simulate(drift=drift)
    days = np.arange(max(LAGS), len(orders))
    design = np.array([features(orders, d, promo[d]) for d in days])
    train, calibration, test = days < 840, (days >= 840) & (days < 980), days >= 980
    target = orders[days]
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=160, max_leaf_nodes=15,
        learning_rate=0.06, l2_regularization=1.0, early_stopping=False,
        random_state=17,
    )
    model.fit(design[train], target[train])
    cal_pred = np.maximum(0, model.predict(design[calibration]))
    radius = conformal_radius(np.abs(target[calibration] - cal_pred))
    forecast = np.maximum(0, model.predict(design[test]))
    actual = target[test]
    baseline = orders[days[test] - 7]
    on_promo = promo[days[test]]
    metrics = {
        "nominal_coverage": 0.90,
        "calibration_radius": radius,
        "overall": summarize(actual, baseline, forecast, radius),
        "promotion": summarize(actual[on_promo], baseline[on_promo], forecast[on_promo], radius),
        "regular": summarize(actual[~on_promo], baseline[~on_promo], forecast[~on_promo], radius),
    }
    rows = [
        ((START + timedelta(days=int(d))).isoformat(), int(p), int(y), int(b),
         round(float(f), 4), round(max(0, float(f) - radius), 4), round(float(f) + radius, 4))
        for d, p, y, b, f in zip(days[test], on_promo, actual, baseline, forecast)
    ]
    return metrics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for scenario in ("stationary_lift", "weaker_promo_lift"):
        results[scenario], rows = backtest(drift=scenario == "weaker_promo_lift")
        with (args.out / f"{scenario}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["date", "promotion", "orders", "seasonal_naive", "forecast", "lo90", "hi90"])
            writer.writerows(rows)
    report = json.dumps(results, indent=2)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
