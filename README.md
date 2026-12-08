# Demand Forecast Lab

A small ML engineering case study: forecast tomorrow's order volume and estimate how uncertain the forecast is. The operational decision is how much capacity to plan for tomorrow. The dataset is **synthetic** so the entire experiment runs offline after installing dependencies; the numbers are not a claim about real retail demand.

### Results on 140 held-out days

| Test scenario | Last-week MAE | Model MAE | Nominal 90% interval coverage | Promo-day bias |
|---|---:|---:|---:|---:|
| Unchanged promo lift | 14.96 | **9.16** | 87.1% | −10.88 |
| Weaker promo lift | 11.34 | **9.52** | 86.4% | +8.74 |

MAE is mean absolute error in orders/day; bias is predicted minus actual orders. The model reduces error by **38.8%** in the reference scenario, but only **16.1%** after the promotion effect changes. On the 18 held-out promotion days, the interval covers **77.8%** in both scenarios and the bias flips from underforecasting to overforecasting. These are diagnostic results, not release thresholds; the subgroup is small.

![Actual demand, forecast, and uncertainty during the first 56 held-out days with a weaker promo lift](results/holdout.svg)

### Experiment design

- **At prediction time:** previous days' actual orders, tomorrow's calendar, and its booked promotion flag. Lags 1, 7, and 14 and a trailing 7-day mean use only orders finalized before the target day. Each prediction is one day ahead; this is not a forecast made 140 days in advance.
- **Model:** histogram gradient boosting with absolute-error loss. Baseline: orders on the same weekday one week earlier. Both use the same held-out dates.
- **Chronological split:** 826 usable training rows after a 14-day warm-up, then 140 days to calibrate the interval, then 140 days to test. No shuffling, tuning on test, or retraining during the test.
- **Intervals:** the rank-adjusted 90th percentile of absolute calibration residuals defines the interval half-width. It is fixed before the test. Temporal dependence and drift break the assumptions for a distribution-free coverage guarantee here; report empirical coverage instead.
- **Stress scenario:** the synthetic promotion lift drops from 27 to 7 expected orders only during the test. Training and calibration data, including the promo schedule, are identical across scenarios. The simulator also has weekday and yearly seasonality, trend, and Poisson noise.

If this were deployed, I'd compare against a promotion-aware seasonal baseline on real data across several rolling cutoffs, and monitor MAE, signed bias, and coverage separately on promo and regular days. A sustained promo-day miss would trigger an investigation before recalibrating or retraining. The demo has no deployment or claim of production reliability.

### Run locally

Requires Python 3.12. After cloning:

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python forecast.py --out results
python plot.py
```

[Metrics JSON](results/metrics.json) · [Reference predictions](results/stationary_lift.csv) · [Drift predictions](results/weaker_promo_lift.csv)

Tests enforce causal feature construction, isolation of the stress period, correct calibration ranks, and output integrity. The included GitHub Actions workflow runs the tests and reproduces both scenarios.
