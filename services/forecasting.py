"""Experimental Predictive Distress & Wellbeing Trend Forecasting Pipeline.

- Strictly separates current distress estimation, historical trend detection, and future forecasting.
- Uses chronological train/validation splitting (zero future-data leakage).
- Evaluates lightweight baselines (Moving Average, Exponential Smoothing, Linear Regression) using MAE and RMSE.
- Never triggers emergency interventions solely from an experimental forecast.
"""

import math
import statistics
from typing import Dict, Any, List, Optional, Tuple


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _mae_rmse(actual: List[float], pred: List[float]) -> Tuple[float, float]:
    if not actual or len(actual) != len(pred):
        return 0.0, 0.0
    errs = [abs(a - p) for a, p in zip(actual, pred)]
    sq = [(a - p) ** 2 for a, p in zip(actual, pred)]
    return round(sum(errs) / len(errs), 4), round(math.sqrt(sum(sq) / len(sq)), 4)


def _predict_moving_average(history: List[float], horizon: int = 3, window: int = 3) -> List[float]:
    buf = list(history)
    preds = []
    for _ in range(horizon):
        w = buf[-min(window, len(buf)):]
        p = sum(w) / len(w)
        preds.append(p)
        buf.append(p)
    return preds


def _predict_exp_smoothing(history: List[float], horizon: int = 3, alpha: float = 0.45) -> List[float]:
    level = history[0]
    for v in history[1:]:
        level = alpha * v + (1.0 - alpha) * level
    return [level for _ in range(horizon)]


def _predict_linear_trend(history: List[float], horizon: int = 3) -> List[float]:
    n = len(history)
    if n < 2:
        return [history[-1]] * horizon
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(history) / n
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, history)) / denom if denom > 1e-9 else 0.0
    # Dampen slope slightly to prevent runaway extrapolation on short noisy series
    slope = max(-0.15, min(0.15, slope))
    intercept = my - slope * mx
    return [intercept + slope * (n + h) for h in range(horizon)]


def _chronological_walk_forward_eval(series: List[float]) -> Dict[str, Dict[str, float]]:
    """Evaluates all 3 models with strict walk-forward chronological splitting (no future leakage)."""
    models = {
        "moving_average": lambda h: _predict_moving_average(h, horizon=1)[0],
        "exponential_smoothing": lambda h: _predict_exp_smoothing(h, horizon=1)[0],
        "linear_trend": lambda h: _predict_linear_trend(h, horizon=1)[0],
    }
    min_train = 4
    if len(series) <= min_train:
        return {m: {"mae": 0.0, "rmse": 0.0} for m in models}

    actuals = series[min_train:]
    metrics: Dict[str, Dict[str, float]] = {}
    for name, fn in models.items():
        preds = [fn(series[:t]) for t in range(min_train, len(series))]
        mae, rmse = _mae_rmse(actuals, preds)
        metrics[name] = {"mae": mae, "rmse": rmse}
    return metrics


def compute_distress_forecast(
    daily_records: List[Dict[str, Any]],
    consent_granted: bool = True,
    min_days: int = 7,
    horizon: int = 3,
) -> Dict[str, Any]:
    """Produces a consent-gated, uncertainty-aware experimental 3-day distress forecast."""
    if not consent_granted:
        return {
            "status": "consent_required",
            "label": "Experimental Wellbeing Trend Estimation",
            "message": "Enable 'Wellbeing Analytics' consent in Privacy & Settings to view experimental distress forecasting.",
        }

    # Build chronological distress series (using recorded distress_score or normalized stress/mood proxy)
    series: List[Tuple[str, float]] = []
    for d in daily_records:
        ds = d.get("distress_score")
        if ds is None and d.get("stress") is not None and d.get("mood") is not None:
            ds = round(_clamp((float(d["stress"]) + (10.0 - float(d["mood"]))) / 20.0, 0.0, 1.0), 3)
        if ds is not None and d.get("date"):
            series.append((str(d["date"]), float(ds)))

    if len(series) < min_days:
        return {
            "status": "insufficient_data",
            "label": "Experimental Wellbeing Trend Estimation",
            "days_available": len(series),
            "min_days_required": min_days,
            "message": f"Abstaining from forecasting: {len(series)}/{min_days} consented check-in days available.",
        }

    vals = [v for _, v in series]
    dates = [dt for dt, _ in series]
    eval_metrics = _chronological_walk_forward_eval(vals)
    best_model = min(eval_metrics.items(), key=lambda kv: (kv[1]["rmse"], kv[1]["mae"]))[0]

    if best_model == "exponential_smoothing":
        raw_preds = _predict_exp_smoothing(vals, horizon=horizon)
    elif best_model == "linear_trend":
        raw_preds = _predict_linear_trend(vals, horizon=horizon)
    else:
        raw_preds = _predict_moving_average(vals, horizon=horizon)

    # Estimate uncertainty from walk-forward RMSE
    rmse = max(0.03, eval_metrics[best_model]["rmse"])
    band = round(1.64 * rmse, 3)

    forecasts = []
    for idx, p in enumerate(raw_preds, start=1):
        est = round(_clamp(p, 0.0, 1.0), 3)
        forecasts.append({
            "day_offset": idx,
            "label": f"Day +{idx}",
            "estimated_distress": est,
            "lower_bound": round(_clamp(est - band, 0.0, 1.0), 3),
            "upper_bound": round(_clamp(est + band, 0.0, 1.0), 3),
        })

    baseline_mean = round(statistics.mean(vals), 3)
    latest_val = vals[-1]
    end_est = forecasts[-1]["estimated_distress"]
    delta = round(end_est - latest_val, 3)
    trend_dir = "increasing" if delta > 0.05 else ("improving" if delta < -0.05 else "stable")

    contributing = []
    recent = daily_records[-3:]
    if recent and any(r.get("stress", 0) >= 6.5 for r in recent):
        contributing.append("elevated recent stress")
    if recent and any(r.get("sleep_quality", 10) <= 4.5 for r in recent):
        contributing.append("reduced sleep quality")
    if recent and any(r.get("isolation_score", 0) >= 6.0 for r in recent):
        contributing.append("higher social isolation")
    if not contributing:
        contributing.append("recent check-in distress trajectory")

    supportive_actions = [
        "Keep a consistent wind-down routine over the next 2–3 evenings.",
        "Use a brief 3-minute breathing or grounding exercise if tension rises.",
    ]
    if trend_dir == "increasing":
        supportive_actions.append("Consider requesting a voluntary counselor check-in if the trend feels heavy.")

    return {
        "status": "ready",
        "label": "Experimental Wellbeing Trend Estimation (Non-Diagnostic)",
        "selected_model": best_model,
        "model_metrics": eval_metrics,
        "historical_dates": dates[-14:],
        "historical_scores": [round(v, 3) for v in vals[-14:]],
        "personal_baseline_mean": baseline_mean,
        "latest_score": round(latest_val, 3),
        "trend_direction": trend_dir,
        "uncertainty_band": band,
        "forecasts": forecasts,
        "contributing_indicators": contributing,
        "supporting_evidence": f"Chronological walk-forward evaluation over {len(vals)} check-in days (best RMSE={eval_metrics[best_model]['rmse']}).",
        "supportive_actions": supportive_actions,
        "limitations": "Experimental statistical trend estimation on self-reported check-ins only; not clinically validated and never triggers emergency alerts.",
    }


def evaluate_forecasting_on_synthetic_cohort(n_users: int = 12, days_per_user: int = 21) -> Dict[str, Any]:
    """Benchmarks Moving Average, Exponential Smoothing, and Linear Trend on synthetic longitudinal records."""
    agg: Dict[str, List[Tuple[float, float]]] = {
        "moving_average": [],
        "exponential_smoothing": [],
        "linear_trend": [],
    }
    for u in range(n_users):
        base = 0.25 + (u % 4) * 0.08
        slope = 0.012 if (u % 2 == 0) else -0.008
        series = [
            round(_clamp(base + slope * d + 0.04 * math.sin(d + u), 0.05, 0.95), 3)
            for d in range(days_per_user)
        ]
        m = _chronological_walk_forward_eval(series)
        for k in agg:
            agg[k].append((m[k]["mae"], m[k]["rmse"]))

    summary = {
        k: {
            "mean_mae": round(sum(x[0] for x in v) / len(v), 4),
            "mean_rmse": round(sum(x[1] for x in v) / len(v), 4),
        }
        for k, v in agg.items()
    }
    best = min(summary.items(), key=lambda kv: kv[1]["mean_rmse"])[0]
    return {
        "dataset_type": "synthetic_longitudinal_cohort",
        "users_evaluated": n_users,
        "days_per_user": days_per_user,
        "models": summary,
        "best_baseline_model": best,
        "note": "Evaluated with strict chronological walk-forward splitting; no future-data leakage.",
    }
