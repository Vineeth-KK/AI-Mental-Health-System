# services/intelligence.py
"""Phase 4: Personal Wellbeing Intelligence, Smart Emotional Pattern Detection,
and Explainable AI Decision System.
Strictly non-diagnostic, consent-gated, user-isolated, and deterministic for all statistics.
"""

import json
import math
import hashlib
import statistics
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional, Tuple

from flask import current_app, has_app_context
from extensions import db
from models.checkin import CheckIn
from models.journal import JournalEntry
from models.chat import ChatMessage
from models.intelligence import ConfirmedTheme, WellbeingInsight
from models.planning import WellbeingPlan
from services.privacy import has_consent, log_audit
from services.tracing import get_user_traces

logger = logging.getLogger(__name__)

INDICATORS = ("mood", "anxiety", "stress", "sleep_quality", "isolation_score", "distress_score")

THEME_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "academic_pressure": {
        "label": "Academic & Exam Pressure",
        "keywords": ("exam", "exams", "study", "studying", "grades", "assignment", "deadline", "syllabus", "concentrate", "പരീക്ഷ", "പഠനം", "परीक्षा", "पढ़ाई", "pareeksha", "padhai"),
    },
    "sleep_disruption": {
        "label": "Sleep Disruption & Fatigue",
        "keywords": ("sleep", "insomnia", "sleepless", "tired", "exhausted", "fatigue", "awake", "nightmare", "ഉറക്ക", "ക്ഷീണം", "नींद", "थकान", "urakkam", "urangunnilla", "neend"),
    },
    "workload_burnout": {
        "label": "Workload & Overwhelm",
        "keywords": ("overwhelm", "overwhelmed", "burnout", "workload", "pressure", "busy", "drained", "frustrated", "സമ്മർദ്ദം", "തളർച്ച", "दबाव", "तनाव", "tension", "thakawat"),
    },
    "social_connection": {
        "label": "Social Connection & Loneliness",
        "keywords": ("lonely", "loneliness", "isolated", "isolation", "alone", "friends", "family", "connection", "ഒറ്റപ്പെടൽ", "ഏകാന്തത", "अकेलापन", "अकेला", "ottappedal", "akela"),
    },
    "anxiety_overwhelm": {
        "label": "Anxiety & Worry",
        "keywords": ("anxious", "anxiety", "panic", "worry", "worried", "nervous", "afraid", "scared", "ഉത്കണ്ഠ", "ഭയം", "चिंता", "घबराहट", "pedi", "ghabrahat"),
    },
    "gratitude_positive": {
        "label": "Gratitude & Positive Moments",
        "keywords": ("grateful", "happy", "calm", "peaceful", "relieved", "relaxed", "joy", "wonderful", "walk", "സന്തോഷം", "സമാധാനം", "खुश", "शांति", "santhosham", "khushi"),
    },
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc_date_str(ts: Any) -> Optional[str]:
    if isinstance(ts, datetime):
        dt = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%d")
    if isinstance(ts, str) and ts.strip():
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            return ts[:10] if len(ts) >= 10 else None
    return None


def aggregate_daily_checkins(checkins: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregates raw check-ins by UTC date (averaging multiple entries per day).
    Filters invalid out-of-range values and never treats missing days as zero.
    """
    by_day: Dict[str, List[Dict[str, float]]] = {}
    for c in checkins:
        day = _to_utc_date_str(c.get("timestamp"))
        if not day:
            continue
        valid_row: Dict[str, float] = {}
        ok = True
        for k in ("mood", "anxiety", "stress", "sleep_quality", "isolation_score"):
            try:
                v = float(c[k])
            except (KeyError, TypeError, ValueError):
                ok = False
                break
            if not (1.0 <= v <= 10.0):
                ok = False
                break
            valid_row[k] = v
        if not ok:
            continue
        try:
            ds = float(c.get("distress_score")) if c.get("distress_score") is not None else None
        except (TypeError, ValueError):
            ds = None
        if ds is not None and 0.0 <= ds <= 1.0:
            valid_row["distress_score"] = ds
        by_day.setdefault(day, []).append(valid_row)

    daily: List[Dict[str, Any]] = []
    for day in sorted(by_day.keys()):
        rows = by_day[day]
        item: Dict[str, Any] = {"date": day, "entries_count": len(rows)}
        for k in INDICATORS:
            vals = [r[k] for r in rows if k in r]
            if vals:
                item[k] = round(sum(vals) / len(vals), 3)
        daily.append(item)
    return daily


def compute_personal_baseline(daily_records: List[Dict[str, Any]], min_days: int = 5) -> Dict[str, Any]:
    """Computes user-specific statistical baseline (mean, median, stdev, MAD) for each indicator."""
    if len(daily_records) < min_days:
        return {
            "status": "insufficient_data",
            "days_available": len(daily_records),
            "min_days_required": min_days,
            "metrics": {},
        }

    metrics: Dict[str, Dict[str, Any]] = {}
    for k in INDICATORS:
        vals = [float(d[k]) for d in daily_records if d.get(k) is not None]
        if len(vals) < min_days:
            continue
        med = statistics.median(vals)
        mean = statistics.mean(vals)
        stdev = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        abs_devs = [abs(v - med) for v in vals]
        mad = statistics.median(abs_devs)
        latest = vals[-1]
        if mad > 1e-9:
            robust_z = 0.6745 * (latest - med) / mad
        elif stdev > 1e-9:
            robust_z = (latest - mean) / stdev
        else:
            robust_z = 0.0  # Constant indicator — zero deviation

        metrics[k] = {
            "count": len(vals),
            "mean": round(mean, 3),
            "median": round(med, 3),
            "stdev": round(stdev, 3),
            "mad": round(mad, 3),
            "latest": round(latest, 3),
            "robust_z": round(robust_z, 3),
        }

    return {
        "status": "ready" if metrics else "insufficient_data",
        "baseline_quality": "established" if len(daily_records) >= 14 else ("preliminary" if metrics else "insufficient"),
        "days_available": len(daily_records),
        "min_days_required": min_days,
        "metrics": metrics,
    }


def detect_baseline_anomalies(baseline: Dict[str, Any], z_threshold: float = 2.0) -> List[Dict[str, Any]]:
    """Conservative anomaly detection producing non-diagnostic observations for user review."""
    if baseline.get("status") != "ready":
        return []
    anomalies = []
    for k, m in (baseline.get("metrics") or {}).items():
        rz = float(m.get("robust_z", 0.0))
        if abs(rz) >= z_threshold:
            direction = "above" if rz > 0 else "below"
            anomalies.append({
                "indicator": k,
                "latest": m["latest"],
                "baseline_median": m["median"],
                "robust_z": rz,
                "observation": f"Recent {k.replace('_', ' ')} ({m['latest']}) is notably {direction} your personal median ({m['median']}).",
            })
    return anomalies


def compute_rolling_and_comparisons(daily_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes 7d/30d rolling averages, weekly/monthly deltas, variability, and completeness."""
    total_days = len(daily_records)
    if total_days == 0:
        return {
            "status": "insufficient_data",
            "days_observed": 0,
            "completeness_7d": 0.0,
            "completeness_30d": 0.0,
            "rolling_7d": {},
            "rolling_30d": {},
            "weekly_comparison": {},
            "monthly_comparison": {},
            "variability": {},
        }

    last_7 = daily_records[-7:]
    prev_7 = daily_records[-14:-7] if total_days >= 10 else []
    last_30 = daily_records[-30:]
    prev_30 = daily_records[-60:-30] if total_days >= 35 else []

    def _avg_map(subset: List[Dict[str, Any]]) -> Dict[str, float]:
        res = {}
        for k in INDICATORS:
            vals = [float(d[k]) for d in subset if d.get(k) is not None]
            if vals:
                res[k] = round(sum(vals) / len(vals), 3)
        return res

    r7 = _avg_map(last_7)
    r30 = _avg_map(last_30)
    p7 = _avg_map(prev_7) if prev_7 else {}
    p30 = _avg_map(prev_30) if prev_30 else {}

    weekly_cmp = {}
    for k, cur in r7.items():
        if k in p7:
            weekly_cmp[k] = {
                "current": cur,
                "previous": p7[k],
                "delta": round(cur - p7[k], 3),
                "current_n": len(last_7),
                "previous_n": len(prev_7),
            }

    monthly_cmp = {}
    for k, cur in r30.items():
        if k in p30:
            monthly_cmp[k] = {
                "current": cur,
                "previous": p30[k],
                "delta": round(cur - p30[k], 3),
            }

    variability = {}
    for k in INDICATORS:
        vals = [float(d[k]) for d in last_30 if d.get(k) is not None]
        if len(vals) >= 2:
            variability[k] = round(statistics.stdev(vals), 3)

    return {
        "status": "ready" if total_days >= 3 else "preliminary",
        "days_observed": total_days,
        "completeness_7d": round(min(1.0, len(last_7) / 7.0), 2),
        "completeness_30d": round(min(1.0, len(last_30) / 30.0), 2),
        "rolling_7d": r7,
        "rolling_30d": r30,
        "weekly_comparison": weekly_cmp,
        "monthly_comparison": monthly_cmp,
        "variability": variability,
    }


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 5:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-9 or dy < 1e-9:
        return None
    return round(num / (dx * dy), 3)


def _rankdata(vals: List[float]) -> List[float]:
    indexed = sorted(enumerate(vals), key=lambda p: p[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 5:
        return None
    return _pearson(_rankdata(xs), _rankdata(ys))


def compute_associations(daily_records: List[Dict[str, Any]], min_days: int = 5) -> List[Dict[str, Any]]:
    """Computes observational Pearson & Spearman associations across paired indicator days."""
    if len(daily_records) < min_days:
        return []

    pairs = [
        ("sleep_quality", "stress", "Sleep Quality vs. Stress"),
        ("sleep_quality", "mood", "Sleep Quality vs. Mood"),
        ("isolation_score", "mood", "Social Isolation vs. Mood"),
        ("anxiety", "sleep_quality", "Anxiety vs. Sleep Quality"),
    ]
    associations = []
    for k1, k2, label in pairs:
        paired = [(float(d[k1]), float(d[k2])) for d in daily_records if d.get(k1) is not None and d.get(k2) is not None]
        if len(paired) < min_days:
            continue
        xs = [p[0] for p in paired]
        ys = [p[1] for p in paired]
        r = _pearson(xs, ys)
        rho = _spearman(xs, ys)
        if r is None and rho is None:
            continue
        strength_val = abs(rho if rho is not None else r)
        if strength_val >= 0.4:
            direction = "negative" if (rho or r or 0.0) < 0 else "positive"
            associations.append({
                "pair": label,
                "indicator_a": k1,
                "indicator_b": k2,
                "n_days": len(paired),
                "pearson_r": r,
                "spearman_rho": rho,
                "direction": direction,
                "note": f"Observational {direction} association across {len(paired)} days (association does not imply causation).",
            })
    return associations


def extract_themes_from_texts(texts: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Extracts candidate recurring themes using lightweight taxonomy keyword scoring."""
    counts: Dict[str, int] = {}
    sources_map: Dict[str, set] = {}
    for item in texts:
        txt = str(item.get("content", "")).lower()
        src = item.get("source_type", "journal")
        if not txt:
            continue
        for key, meta in THEME_TAXONOMY.items():
            if any(kw in txt for kw in meta["keywords"]):
                counts[key] = counts.get(key, 0) + 1
                sources_map.setdefault(key, set()).add(src)

    results = []
    for key, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
        results.append({
            "theme_key": key,
            "theme_label": THEME_TAXONOMY[key]["label"],
            "occurrence_count": cnt,
            "source_type": "multi_source" if len(sources_map.get(key, set())) > 1 else next(iter(sources_map.get(key, {"journal"}))),
        })
    return results


def sync_user_themes(user_id: int, extracted: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Persists proposed themes without overwriting user-confirmed, rejected, or edited statuses."""
    existing = {t.theme_key: t for t in ConfirmedTheme.query.filter_by(user_id=user_id).all()}
    for item in extracted:
        key = item["theme_key"]
        if key in existing:
            rec = existing[key]
            rec.occurrence_count = item["occurrence_count"]
            rec.source_type = item["source_type"]
        else:
            rec = ConfirmedTheme(
                user_id=user_id,
                theme_key=key,
                theme_label=item["theme_label"],
                status="proposed",
                source_type=item["source_type"],
                occurrence_count=item["occurrence_count"],
            )
            db.session.add(rec)
            existing[key] = rec
    db.session.commit()
    return [t.to_dict() for t in existing.values() if t.status != "rejected"]


def build_unified_timeline(
    user_id: int,
    days: int = 30,
    source_filter: Optional[str] = None,
    indicator_filter: Optional[str] = None,
    theme_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Constructs a consent-respecting chronological emotional timeline."""
    cutoff = _utcnow() - timedelta(days=max(1, min(days, 365)))
    events: List[Dict[str, Any]] = []

    if source_filter in (None, "", "all", "checkin"):
        checks = CheckIn.query.filter(CheckIn.user_id == user_id, CheckIn.timestamp >= cutoff).order_by(CheckIn.timestamp.desc()).all()
        for c in checks:
            if indicator_filter and indicator_filter not in INDICATORS:
                continue
            events.append({
                "source": "checkin",
                "timestamp": c.timestamp.isoformat() if c.timestamp else "",
                "title": f"Daily Check-In (Distress: {c.distress_level or 'evaluated'})",
                "summary": f"Mood {c.mood}/10 • Anxiety {c.anxiety}/10 • Stress {c.stress}/10 • Sleep {c.sleep_quality}/10 • Isolation {c.isolation_score}/10",
                "distress_score": c.distress_score,
                "themes": [],
            })

    if source_filter in (None, "", "all", "journal") and has_consent(user_id, "journal_analysis"):
        journals = JournalEntry.query.filter(JournalEntry.user_id == user_id, JournalEntry.created_at >= cutoff).order_by(JournalEntry.created_at.desc()).all()
        for j in journals:
            ex = extract_themes_from_texts([{"content": j.content, "source_type": "journal"}])
            t_keys = [t["theme_key"] for t in ex]
            if theme_filter and theme_filter not in t_keys:
                continue
            events.append({
                "source": "journal",
                "timestamp": j.created_at.isoformat() if j.created_at else "",
                "title": "Journal Reflection",
                "summary": f"Themes: {', '.join(t['theme_label'] for t in ex) if ex else 'General reflection'}",
                "themes": [t["theme_label"] for t in ex],
            })

    if source_filter in (None, "", "all", "chat") and has_consent(user_id, "chat_analysis"):
        chats = ChatMessage.query.filter(
            ChatMessage.user_id == user_id,
            ChatMessage.role == "user",
            ChatMessage.timestamp >= cutoff,
        ).order_by(ChatMessage.timestamp.desc()).limit(100).all()
        for m in chats:
            if not m.distress_score and not m.detected_emotions:
                continue
            ex = extract_themes_from_texts([{"content": m.content, "source_type": "chat"}])
            t_keys = [t["theme_key"] for t in ex]
            if theme_filter and theme_filter not in t_keys:
                continue
            events.append({
                "source": "chat",
                "timestamp": m.timestamp.isoformat() if m.timestamp else "",
                "title": "Companion Conversation Signal",
                "summary": f"Detected emotions: {m.detected_emotions or 'Neutral'}",
                "distress_score": m.distress_score,
                "themes": [t["theme_label"] for t in ex],
            })

    events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    return events[:100]


def _gather_plan_and_feedback_context(user_id: int) -> Dict[str, Any]:
    """Reads active adaptive plan progress, preferences, and prior insight feedback."""
    plan_summary: Dict[str, Any] = {"has_active_plan": False, "completed": 0, "total": 0, "preferences": {}, "recent_activities": []}
    try:
        plan = WellbeingPlan.query.filter_by(user_id=user_id, status="active", invalidated_at=None).order_by(WellbeingPlan.updated_at.desc()).first()
        if plan:
            p_dict = plan.to_dict()
            plan_summary = {
                "has_active_plan": True,
                "goal": p_dict.get("goal"),
                "progress_pct": p_dict.get("progress_pct", 0),
                "completed": p_dict.get("completed_count", 0),
                "total": p_dict.get("total_count", 0),
                "preferences": p_dict.get("preferences", {}),
                "recent_activities": [
                    {"title": a["title"], "category": a["category"], "status": a["status"], "duration_minutes": a["duration_minutes"]}
                    for a in p_dict.get("activities", [])[:6]
                ],
            }
    except Exception:
        pass

    excluded_topics: List[str] = []
    helpful_topics: List[str] = []
    corrections: List[str] = []
    try:
        past_insights = WellbeingInsight.query.filter_by(user_id=user_id).order_by(WellbeingInsight.created_at.desc()).limit(25).all()
        for ins in past_insights:
            fb = (ins.user_feedback or "").lower()
            if fb in ("not_helpful", "not_useful", "incorrect", "irrelevant", "already_tried"):
                excluded_topics.append(f"{ins.title} ({fb})")
            elif fb in ("helpful", "useful"):
                helpful_topics.append(ins.title)
            if ins.user_correction:
                corrections.append(ins.user_correction)
    except Exception:
        pass

    return {
        "plan": plan_summary,
        "excluded_topics": excluded_topics[:8],
        "helpful_topics": helpful_topics[:5],
        "user_corrections": corrections[:5],
    }


def _compute_data_fingerprint(
    daily: List[Dict[str, Any]],
    themes: List[Dict[str, Any]],
    plan_ctx: Dict[str, Any],
    consents: Dict[str, bool],
    journal_count: int,
    chat_count: int,
) -> str:
    payload = {
        "daily": daily[-14:],
        "themes": [(t.get("theme_key"), t.get("status"), t.get("occurrence_count")) for t in themes],
        "plan_progress": (plan_ctx["plan"].get("completed"), plan_ctx["plan"].get("total")),
        "excluded": plan_ctx["excluded_topics"],
        "corrections": plan_ctx["user_corrections"],
        "consents": consents,
        "counts": [journal_count, chat_count],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def compute_wellbeing_intelligence(user_id: int, days: int = 30, use_llm: Any = True) -> Dict[str, Any]:
    """Computes full consent-gated Phase 4 intelligence, patterns, associations, and XAI insights."""
    consents = {
        "wellbeing_analytics": has_consent(user_id, "wellbeing_analytics"),
        "journal_analysis": has_consent(user_id, "journal_analysis"),
        "chat_analysis": has_consent(user_id, "chat_analysis"),
    }

    cutoff = _utcnow() - timedelta(days=max(7, min(days, 365)))
    raw_checks = CheckIn.query.filter(CheckIn.user_id == user_id, CheckIn.timestamp >= cutoff).order_by(CheckIn.timestamp.asc()).all()
    checkin_dicts = [
        {
            "mood": c.mood, "anxiety": c.anxiety, "stress": c.stress,
            "sleep_quality": c.sleep_quality, "isolation_score": c.isolation_score,
            "distress_score": c.distress_score, "timestamp": c.timestamp,
        }
        for c in raw_checks
    ]
    daily = aggregate_daily_checkins(checkin_dicts)
    analytics = compute_rolling_and_comparisons(daily)
    baseline = compute_personal_baseline(daily, min_days=5)
    anomalies = detect_baseline_anomalies(baseline) if consents["wellbeing_analytics"] else []
    associations = compute_associations(daily, min_days=5) if consents["wellbeing_analytics"] else []

    # Consented theme extraction & excerpts
    texts_for_themes: List[Dict[str, str]] = []
    journal_excerpts: List[str] = []
    chat_excerpts: List[str] = []
    data_sources = ["checkins"]
    if consents["journal_analysis"]:
        data_sources.append("journals")
        j_rows = JournalEntry.query.filter(JournalEntry.user_id == user_id, JournalEntry.created_at >= cutoff).order_by(JournalEntry.created_at.desc()).all()
        for j in j_rows:
            texts_for_themes.append({"content": j.content, "source_type": "journal"})
            if len(journal_excerpts) < 4 and j.content:
                journal_excerpts.append(j.content.strip()[:160])
    if consents["chat_analysis"]:
        data_sources.append("chat_signals")
        c_rows = ChatMessage.query.filter(ChatMessage.user_id == user_id, ChatMessage.role == "user", ChatMessage.timestamp >= cutoff).order_by(ChatMessage.timestamp.desc()).all()
        for m in c_rows:
            texts_for_themes.append({"content": m.content, "source_type": "chat"})
            if len(chat_excerpts) < 4 and m.content:
                chat_excerpts.append(m.content.strip()[:140])

    extracted_themes = extract_themes_from_texts(texts_for_themes) if texts_for_themes else []
    themes = sync_user_themes(user_id, extracted_themes) if extracted_themes else [
        t.to_dict() for t in ConfirmedTheme.query.filter_by(user_id=user_id).all() if t.status != "rejected"
    ]

    plan_ctx = _gather_plan_and_feedback_context(user_id)
    if plan_ctx["plan"].get("has_active_plan"):
        data_sources.append("action_plan")

    fingerprint = _compute_data_fingerprint(daily, themes, plan_ctx, consents, len(journal_excerpts), len(chat_excerpts))

    allow_llm = False
    if use_llm == "force":
        allow_llm = True
    elif use_llm:
        is_testing = has_app_context() and bool(current_app.config.get("TESTING"))
        allow_llm = not is_testing

    # Build explainable insights (grounded in real data + optional LLM synthesis)
    insights, report_meta = _build_explainable_insights(
        user_id, daily, analytics, baseline, anomalies, associations, themes, data_sources, consents,
        plan_ctx=plan_ctx, journal_excerpts=journal_excerpts, chat_excerpts=chat_excerpts,
        fingerprint=fingerprint, allow_llm=allow_llm,
    )

    from services.forecasting import compute_distress_forecast
    forecast = compute_distress_forecast(daily, consent_granted=consents["wellbeing_analytics"], min_days=7, horizon=3)

    return {
        "consents": consents,
        "daily_series": daily,
        "analytics": analytics,
        "baseline": baseline,
        "anomalies": anomalies,
        "associations": associations,
        "themes": themes,
        "insights": insights,
        "report_meta": report_meta,
        "forecast": forecast,
        "plan_progress": plan_ctx["plan"],
        "disclaimer": "Personal Wellbeing Intelligence provides non-diagnostic self-monitoring observations only.",
    }


def _synthesize_llm_wellbeing_report(
    user_id: int,
    daily: List[Dict[str, Any]],
    analytics: Dict[str, Any],
    baseline: Dict[str, Any],
    anomalies: List[Dict[str, Any]],
    associations: List[Dict[str, Any]],
    themes: List[Dict[str, Any]],
    plan_ctx: Dict[str, Any],
    journal_excerpts: List[str],
    chat_excerpts: List[str],
    data_sources: List[str],
    executed_agents: List[str],
    fingerprint: str,
) -> Optional[Dict[str, Any]]:
    """Generates a dynamic, evidence-grounded personalised wellbeing report via active LLM."""
    try:
        from services.ai_provider import ai_provider, extract_json_from_text
    except Exception:
        return None

    context_payload = {
        "days_observed": len(daily),
        "rolling_7d": analytics.get("rolling_7d"),
        "weekly_comparison": analytics.get("weekly_comparison"),
        "baseline_status": baseline.get("status"),
        "baseline_metrics": baseline.get("metrics"),
        "anomalies": anomalies[:3],
        "associations": [{"pair": a["pair"], "direction": a["direction"], "n_days": a["n_days"]} for a in associations[:3]],
        "themes": [{"label": t["theme_label"], "status": t["status"], "count": t["occurrence_count"]} for t in themes[:5]],
        "action_plan": plan_ctx["plan"],
        "recent_journal_excerpts": journal_excerpts[:3],
        "recent_chat_excerpts": chat_excerpts[:3],
        "avoid_repeating_or_disliked": plan_ctx["excluded_topics"],
        "user_corrections": plan_ctx["user_corrections"],
    }

    system_prompt = (
        "You are CareAI's Personal Wellbeing Intelligence analyst (non-diagnostic). "
        "Analyze ONLY the provided user metrics, consented journal/chat excerpts, baseline deltas, and action-plan progress. "
        "Never invent numbers, never claim clinical diagnosis, never present correlation as proven causation, "
        "and never repeat topics listed in avoid_repeating_or_disliked. "
        "Return strict JSON with keys: "
        "wellbeing_summary (string), recent_changes (string), recurring_patterns (string), "
        "positive_developments (string), areas_for_attention (string), "
        "next_steps (array of 2-3 specific, achievable action strings adapted to preferences/time), "
        "limitations_and_uncertainty (string), relevance_reason (string)."
    )
    user_prompt = f"User Wellbeing Snapshot:\n{json.dumps(context_payload, default=str)}"

    ai_resp = ai_provider.chat_completion(
        messages=[{"role": "user", "content": user_prompt}],
        system_prompt=system_prompt,
        json_mode=True,
        temperature=0.45,
        task_type="summary",
        user_id=user_id,
    )
    if ai_resp.is_fallback or not ai_resp.content:
        return None

    parsed = ai_resp.parsed_json or extract_json_from_text(ai_resp.content)
    if not isinstance(parsed, dict) or not parsed.get("wellbeing_summary"):
        return None

    next_steps = parsed.get("next_steps") or []
    if isinstance(next_steps, str):
        next_steps = [next_steps]
    summary_text = str(parsed.get("wellbeing_summary", "")).strip()
    expl = {
        "fingerprint": fingerprint,
        "generation_mode": "llm",
        "provider": ai_resp.provider,
        "model": ai_resp.model,
        "observation_period": f"Last {len(daily)} recorded day(s)",
        "data_sources": data_sources,
        "observation_count": len(daily),
        "calculation_method": "Personal baseline + 7-day comparison + consented theme & plan synthesis",
        "contributing_indicators": [k for k in ("mood", "stress", "anxiety", "sleep_quality", "isolation_score") if k in (analytics.get("rolling_7d") or {})],
        "historical_changes": parsed.get("recent_changes", ""),
        "contributing_agents": executed_agents,
        "evidence_references": [f"data_sources:{','.join(data_sources)}", f"fingerprint:{fingerprint}"],
        "relevance_reason": parsed.get("relevance_reason", "Grounded in your recent check-ins, consented reflections, and plan progress."),
        "limitations": parsed.get("limitations_and_uncertainty", "Non-diagnostic self-monitoring; reflects self-reported entries only."),
        "evidence_sufficiency": "repeated_observed_pattern" if len(daily) >= 10 else "preliminary_observation",
        "structured_report": {
            "wellbeing_summary": summary_text,
            "recent_changes": str(parsed.get("recent_changes", "")).strip(),
            "recurring_patterns": str(parsed.get("recurring_patterns", "")).strip(),
            "positive_developments": str(parsed.get("positive_developments", "")).strip(),
            "areas_for_attention": str(parsed.get("areas_for_attention", "")).strip(),
            "next_steps": [str(s).strip() for s in next_steps if str(s).strip()][:3],
            "limitations_and_uncertainty": str(parsed.get("limitations_and_uncertainty", "")).strip(),
        },
    }
    return _persist_or_get_insight(user_id, 30, "Personalised Wellbeing Report", summary_text, expl)


def _build_explainable_insights(
    user_id: int,
    daily: List[Dict[str, Any]],
    analytics: Dict[str, Any],
    baseline: Dict[str, Any],
    anomalies: List[Dict[str, Any]],
    associations: List[Dict[str, Any]],
    themes: List[Dict[str, Any]],
    data_sources: List[str],
    consents: Dict[str, bool],
    plan_ctx: Optional[Dict[str, Any]] = None,
    journal_excerpts: Optional[List[str]] = None,
    chat_excerpts: Optional[List[str]] = None,
    fingerprint: str = "",
    allow_llm: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    plan_ctx = plan_ctx or {"plan": {}, "excluded_topics": [], "helpful_topics": [], "user_corrections": []}
    journal_excerpts = journal_excerpts or []
    chat_excerpts = chat_excerpts or []
    n_days = len(daily)
    recent_traces = get_user_traces(user_id, limit=15)
    executed_agents = sorted({t["agent_name"] for t in recent_traces if t.get("status") == "completed"}) or ["Monitoring Agent"]
    report_meta: Dict[str, Any] = {
        "unchanged_since_last_report": False,
        "generation_mode": "insufficient_data" if n_days < 3 else "deterministic_fallback",
        "fingerprint": fingerprint,
    }

    if n_days < 3:
        return [{
            "id": None,
            "title": "More Check-Ins Needed for Personal Insights",
            "summary": f"You currently have {n_days} day(s) of check-in data. Log at least 3 days for trend insights and 5 days for a personal baseline.",
            "explanation": {
                "generation_mode": "insufficient_data",
                "observation_period": f"Last {n_days} recorded day(s)",
                "data_sources": data_sources,
                "observation_count": n_days,
                "calculation_method": "Minimum sample gate (n >= 3 for trends, n >= 5 for baseline)",
                "contributing_indicators": [],
                "contributing_agents": executed_agents,
                "evidence_references": [],
                "limitations": "Insufficient historical observations to compute reliable trends or baselines.",
                "evidence_sufficiency": "insufficient_evidence",
            },
        }], report_meta

    insights_out: List[Dict[str, Any]] = []

    # Check if a report already exists for this exact data + feedback fingerprint
    cached_report = WellbeingInsight.query.filter_by(
        user_id=user_id, title="Personalised Wellbeing Report", invalidated_at=None
    ).order_by(WellbeingInsight.created_at.desc()).first()
    if cached_report:
        c_dict = cached_report.to_dict()
        if (c_dict.get("explanation") or {}).get("fingerprint") == fingerprint:
            report_meta["unchanged_since_last_report"] = True
            report_meta["generation_mode"] = (c_dict.get("explanation") or {}).get("generation_mode", "cached")
            insights_out.append(c_dict)
        elif allow_llm:
            llm_report = _synthesize_llm_wellbeing_report(
                user_id, daily, analytics, baseline, anomalies, associations, themes,
                plan_ctx, journal_excerpts, chat_excerpts, data_sources, executed_agents, fingerprint
            )
            if llm_report:
                report_meta["generation_mode"] = "llm"
                insights_out.append(llm_report)
    elif allow_llm:
        llm_report = _synthesize_llm_wellbeing_report(
            user_id, daily, analytics, baseline, anomalies, associations, themes,
            plan_ctx, journal_excerpts, chat_excerpts, data_sources, executed_agents, fingerprint
        )
        if llm_report:
            report_meta["generation_mode"] = "llm"
            insights_out.append(llm_report)

    weekly_cmp = analytics.get("weekly_comparison") or {}
    r7 = analytics.get("rolling_7d") or {}

    # 1. Weekly comparison insight (deterministic)
    if "stress" in weekly_cmp:
        sc = weekly_cmp["stress"]
        direction = "increased" if sc["delta"] > 0.3 else ("decreased" if sc["delta"] < -0.3 else "remained steady")
        sufficiency = "repeated_observed_pattern" if n_days >= 10 else "preliminary_observation"
        title = f"Weekly Stress {direction.capitalize()}"
        summary = (
            f"Your average recorded stress {direction} from {sc['previous']:.1f} to {sc['current']:.1f} "
            f"compared with the previous period, based on {sc['current_n']} and {sc['previous_n']} check-in day(s)."
        )
        expl = {
            "observation_period": "Current 7-day window vs. prior 7-day window",
            "data_sources": ["checkins"],
            "observation_count": sc["current_n"] + sc["previous_n"],
            "indicator_values": sc,
            "baseline_comparison": baseline.get("metrics", {}).get("stress"),
            "calculation_method": "Daily UTC mean aggregation followed by 7-day period delta",
            "contributing_indicators": ["stress"],
            "contributing_agents": executed_agents,
            "evidence_references": [f"checkins:last_{sc['current_n']}d"],
            "limitations": "Self-reported scale (1–10); missing days are excluded rather than imputed.",
            "evidence_sufficiency": sufficiency,
        }
        insights_out.append(_persist_or_get_insight(user_id, 7, title, summary, expl))
    elif "mood" in r7:
        title = "Recent 7-Day Wellbeing Summary"
        summary = f"Across {len(daily[-7:])} recent check-in day(s), your average mood is {r7['mood']:.1f}/10 and average stress is {r7.get('stress', 0):.1f}/10."
        expl = {
            "observation_period": "Last 7 days",
            "data_sources": ["checkins"],
            "observation_count": len(daily[-7:]),
            "indicator_values": r7,
            "baseline_comparison": baseline.get("metrics", {}),
            "calculation_method": "7-day rolling mean over UTC daily aggregates",
            "contributing_indicators": ["mood", "stress"],
            "contributing_agents": executed_agents,
            "evidence_references": [f"checkins:{len(daily[-7:])}d"],
            "limitations": "At least 10 days are needed for a two-week comparison.",
            "evidence_sufficiency": "preliminary_observation",
        }
        insights_out.append(_persist_or_get_insight(user_id, 7, title, summary, expl))

    # 2. Observational association insight (only if wellbeing_analytics consent granted)
    if consents.get("wellbeing_analytics") and associations:
        top_a = associations[0]
        expl_a = {
            "observation_period": "Last 30 days",
            "data_sources": ["checkins"],
            "observation_count": top_a["n_days"],
            "indicator_values": {"pearson_r": top_a["pearson_r"], "spearman_rho": top_a["spearman_rho"]},
            "calculation_method": "Pearson r & Spearman rank correlation over paired UTC days (n >= 5)",
            "contributing_indicators": [top_a["indicator_a"], top_a["indicator_b"]],
            "contributing_agents": executed_agents,
            "evidence_references": [f"paired_days:{top_a['n_days']}"],
            "limitations": "Statistical association does not establish causation; external confounders may apply.",
            "evidence_sufficiency": "repeated_observed_pattern",
        }
        insights_out.append(_persist_or_get_insight(user_id, 30, f"Pattern: {top_a['pair']}", top_a["note"], expl_a))

    # 3. Confirmed theme insight
    confirmed = [t for t in themes if t.get("status") == "confirmed"]
    if confirmed:
        t0 = confirmed[0]
        expl_t = {
            "observation_period": "Last 30 days",
            "data_sources": [s for s in data_sources if s != "checkins"] or data_sources,
            "observation_count": t0["occurrence_count"],
            "calculation_method": "Taxonomy keyword frequency + explicit user confirmation",
            "contributing_indicators": [],
            "contributing_agents": executed_agents,
            "evidence_references": [f"theme:{t0['theme_key']}"],
            "limitations": "Reflects user-confirmed recurring topics across consented entries.",
            "evidence_sufficiency": "user_confirmed_theme",
        }
        insights_out.append(_persist_or_get_insight(
            user_id, 30, f"Confirmed Theme: {t0['theme_label']}",
            f"You confirmed '{t0['theme_label']}' as a recurring theme ({t0['occurrence_count']} mention(s) in consented entries).",
            expl_t,
        ))

    return insights_out, report_meta


def _persist_or_get_insight(user_id: int, period_days: int, title: str, summary: str, explanation: Dict[str, Any]) -> Dict[str, Any]:
    existing = WellbeingInsight.query.filter_by(
        user_id=user_id, title=title, invalidated_at=None
    ).order_by(WellbeingInsight.created_at.desc()).first()
    if existing and existing.summary == summary:
        return existing.to_dict()

    rec = WellbeingInsight(
        user_id=user_id,
        period_days=period_days,
        title=title,
        summary=summary,
        evidence_json=json.dumps(explanation),
    )
    db.session.add(rec)
    db.session.commit()
    return rec.to_dict()


def invalidate_user_insights(user_id: int) -> int:
    """Invalidates cached derived insights when source journals/chats are deleted or consent is withdrawn."""
    now = _utcnow()
    rows = WellbeingInsight.query.filter_by(user_id=user_id, invalidated_at=None).all()
    for r in rows:
        r.invalidated_at = now
    if rows:
        db.session.commit()
    return len(rows)
