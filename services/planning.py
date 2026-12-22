# services/planning.py
"""Phase 5: Adaptive Wellbeing Action Plan Engine.
Uses a validated non-clinical activity catalogue, source-specific consent checks,
transparent preference/rule-based adaptation (not RL), and Phase 4 XAI evidence attribution.
"""

import json
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

from extensions import db
from models.checkin import CheckIn
from models.intelligence import ConfirmedTheme
from models.planning import WellbeingPlan, PlanActivity, ActivityFeedback, PlanRevision
from services.privacy import has_consent, log_audit
from services.rag import rag_service

logger = logging.getLogger(__name__)

# Validated non-diagnostic wellbeing activity catalogue covering all 9 required categories
ACTIVITY_CATALOG: Dict[str, Dict[str, Any]] = {
    "breath_478": {
        "catalog_id": "breath_478",
        "title": "4-7-8 Parasympathetic Breathing",
        "category": "Optional Breathing Exercises",
        "default_minutes": 3,
        "short_minutes": 2,
        "description": "Inhale gently for 4 counts, hold for 7 counts, exhale slowly for 8 counts (3-4 cycles).",
        "evidence_ref": "anxiety_management.txt",
        "limitations": [],
    },
    "grounding_54321": {
        "catalog_id": "grounding_54321",
        "title": "5-4-3-2-1 Sensory Grounding",
        "category": "Gentle Relaxation",
        "default_minutes": 5,
        "short_minutes": 3,
        "description": "Notice 5 sights, 4 textures, 3 sounds, 2 scents, and 1 calm anchor thought.",
        "evidence_ref": "anxiety_management.txt",
        "limitations": [],
    },
    "pmr_release": {
        "catalog_id": "pmr_release",
        "title": "Progressive Muscle Relaxation",
        "category": "Gentle Relaxation",
        "default_minutes": 15,
        "short_minutes": 5,
        "description": "Gently tense and release major muscle groups from shoulders to feet to discharge tension.",
        "evidence_ref": "stress_management.txt",
        "limitations": ["physical_strain"],
    },
    "gratitude_journal": {
        "catalog_id": "gratitude_journal",
        "title": "Brief Reflective Journaling",
        "category": "Journaling",
        "default_minutes": 10,
        "short_minutes": 5,
        "description": "Write 3 short observations about what felt manageable or supportive today.",
        "evidence_ref": "emotional_wellbeing.txt",
        "limitations": [],
    },
    "gentle_walk": {
        "catalog_id": "gentle_walk",
        "title": "Comfortable Daylight Walk or Stretch",
        "category": "Comfortable Physical Activity",
        "default_minutes": 15,
        "short_minutes": 5,
        "description": "Take a relaxed, low-effort walk or gentle seated stretch at your own pace.",
        "evidence_ref": "emotional_wellbeing.txt",
        "limitations": ["mobility_limit", "physical_strain"],
    },
    "digital_sunset": {
        "catalog_id": "digital_sunset",
        "title": "Evening Digital Sunset Wind-Down",
        "category": "Sleep Routine Preparation",
        "default_minutes": 20,
        "short_minutes": 10,
        "description": "Dim screens and switch to quiet reading or calm audio before your target bedtime.",
        "evidence_ref": "sleep_hygiene.txt",
        "limitations": [],
    },
    "micro_break": {
        "catalog_id": "micro_break",
        "title": "Structured Rest & Hydration Break",
        "category": "Breaks and Rest",
        "default_minutes": 5,
        "short_minutes": 3,
        "description": "Step away from tasks, drink water, and rest your eyes for a few quiet minutes.",
        "evidence_ref": "stress_management.txt",
        "limitations": [],
    },
    "micro_reachout": {
        "catalog_id": "micro_reachout",
        "title": "Low-Pressure Friend Check-In",
        "category": "Social Connection",
        "default_minutes": 5,
        "short_minutes": 2,
        "description": "Send a brief, no-pressure hello message to someone you trust.",
        "evidence_ref": "social_connection.txt",
        "limitations": [],
    },
    "self_care_tea": {
        "catalog_id": "self_care_tea",
        "title": "Mindful Self-Care Pause",
        "category": "General Self-Care",
        "default_minutes": 10,
        "short_minutes": 5,
        "description": "Enjoy a warm non-caffeinated drink or quiet sensory reset without multitasking.",
        "evidence_ref": "emotional_wellbeing.txt",
        "limitations": [],
    },
    "priority_triage": {
        "catalog_id": "priority_triage",
        "title": "Gentle Next-Step Task Triage",
        "category": "Time Management",
        "default_minutes": 10,
        "short_minutes": 5,
        "description": "Pick just 1-2 realistic priorities for today and defer non-urgent items.",
        "evidence_ref": "stress_management.txt",
        "limitations": [],
    },
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _derive_feedback_profile(user_id: int) -> Dict[str, Any]:
    """Computes transparent rule-based preference signals from prior ActivityFeedback."""
    rows = ActivityFeedback.query.filter_by(user_id=user_id).order_by(ActivityFeedback.created_at.desc()).limit(50).all()
    limited_time_hits = 0
    excluded_ids = set()
    preferred_categories = set()
    disliked_categories = set()

    for fb in rows:
        act = db.session.get(PlanActivity, fb.activity_id)
        if fb.reason_code == "limited_time" or fb.feedback_type == "too_difficult":
            limited_time_hits += 1
        if fb.feedback_type in ("not_suitable", "prefer_different"):
            if act:
                excluded_ids.add(act.catalog_id)
                disliked_categories.add(act.category)
        if fb.feedback_type == "helpful" and act:
            preferred_categories.add(act.category)
        if fb.reason_code == "prefer_journaling":
            preferred_categories.add("Journaling")

    return {
        "prefer_short": limited_time_hits >= 1,
        "excluded_ids": sorted(excluded_ids),
        "preferred_categories": sorted(preferred_categories),
        "disliked_categories": sorted(disliked_categories),
        "feedback_count": len(rows),
    }


def _select_activities(
    goal: str,
    period: str,
    max_minutes: int,
    limitations: List[str],
    preferred_categories: List[str],
    feedback_profile: Dict[str, Any],
    latest_checkin: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Deterministically selects and validates 3 (daily) or 5 (weekly) suitable activities."""
    excluded = set(feedback_profile.get("excluded_ids", []))
    lim_set = {str(x).strip().lower() for x in limitations if str(x).strip()}
    pref_cats = set(preferred_categories) | set(feedback_profile.get("preferred_categories", []))
    prefer_short = feedback_profile.get("prefer_short", False) or max_minutes <= 10
    goal_l = goal.lower()

    scored: List[tuple] = []
    for cid, item in ACTIVITY_CATALOG.items():
        if cid in excluded:
            continue
        if any(lim in lim_set for lim in item["limitations"]):
            continue
        dur = item["short_minutes"] if prefer_short else item["default_minutes"]
        if dur > max_minutes:
            dur = item["short_minutes"]
        if dur > max_minutes:
            continue

        score = 1.0
        if item["category"] in pref_cats:
            score += 3.0
        if any(w in goal_l for w in ("sleep", "rest", "night")) and cid in ("digital_sunset", "breath_478"):
            score += 2.5
        if any(w in goal_l for w in ("stress", "calm", "anx", "overwhelm")) and cid in ("breath_478", "grounding_54321", "priority_triage", "micro_break"):
            score += 2.5
        if any(w in goal_l for w in ("journal", "reflect")) and cid == "gratitude_journal":
            score += 3.0
        if any(w in goal_l for w in ("social", "lonely", "friend")) and cid == "micro_reachout":
            score += 2.5

        if latest_checkin:
            if float(latest_checkin.get("sleep_quality", 10)) <= 5 and cid == "digital_sunset":
                score += 1.5
            if float(latest_checkin.get("stress", 0)) >= 7 and cid in ("breath_478", "micro_break"):
                score += 1.5
            if float(latest_checkin.get("isolation_score", 0)) >= 7 and cid == "micro_reachout":
                score += 1.5

        scored.append((score, dur, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    target_n = 3 if period == "daily" else 5
    selected = scored[:target_n]
    slots = ["Morning", "Midday", "Evening"] if period == "daily" else ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5"]

    out = []
    for idx, (_, dur, item) in enumerate(selected):
        out.append({
            "catalog_id": item["catalog_id"],
            "title": item["title"],
            "category": item["category"],
            "duration_minutes": dur,
            "scheduled_slot": slots[idx % len(slots)],
            "description": item["description"],
            "evidence_ref": item["evidence_ref"],
        })
    return out


def validate_plan_activities(activities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rejects unknown catalog_ids, unsafe durations, or ungrounded items."""
    valid = []
    for a in activities:
        cid = a.get("catalog_id")
        if cid not in ACTIVITY_CATALOG:
            continue
        dur = int(a.get("duration_minutes", 5))
        if dur < 1 or dur > 60:
            dur = ACTIVITY_CATALOG[cid]["short_minutes"]
        valid.append({
            "catalog_id": cid,
            "title": ACTIVITY_CATALOG[cid]["title"],
            "category": ACTIVITY_CATALOG[cid]["category"],
            "duration_minutes": dur,
            "scheduled_slot": str(a.get("scheduled_slot", "Today"))[:32],
            "description": ACTIVITY_CATALOG[cid]["description"],
            "evidence_ref": ACTIVITY_CATALOG[cid]["evidence_ref"],
        })
    return valid


def generate_or_adapt_plan(
    user_id: int,
    goal: str = "Build steady daily calm and restorative rest",
    period: str = "daily",
    max_minutes: int = 15,
    limitations: Optional[List[str]] = None,
    preferred_categories: Optional[List[str]] = None,
    adaptation_reason: Optional[str] = None,
    executed_agents: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Generates or adapts a versioned, consent-aware, explainable WellbeingPlan."""
    clean_goal = (goal or "Build steady daily calm and restorative rest").strip()[:255]
    clean_period = period if period in ("daily", "weekly") else "daily"
    clean_max = max(2, min(int(max_minutes or 15), 60))
    lims = limitations or []
    pref_cats = preferred_categories or []

    # Consent checks
    allow_analytics = has_consent(user_id, "wellbeing_analytics")
    allow_memory = has_consent(user_id, "ai_memory")

    latest_ci_dict = None
    if allow_analytics:
        ci = CheckIn.query.filter_by(user_id=user_id).order_by(CheckIn.timestamp.desc()).first()
        if ci:
            latest_ci_dict = {
                "mood": ci.mood, "stress": ci.stress, "anxiety": ci.anxiety,
                "sleep_quality": ci.sleep_quality, "isolation_score": ci.isolation_score,
            }

    confirmed_themes = []
    if allow_analytics:
        confirmed_themes = [
            t.theme_label for t in ConfirmedTheme.query.filter_by(user_id=user_id, status="confirmed").all()
        ]

    fb_profile = _derive_feedback_profile(user_id)
    selected = _select_activities(
        goal=clean_goal,
        period=clean_period,
        max_minutes=clean_max,
        limitations=lims,
        preferred_categories=pref_cats,
        feedback_profile=fb_profile,
        latest_checkin=latest_ci_dict,
    )
    validated = validate_plan_activities(selected)

    # Grounded RAG evidence lookup (hybrid RRF with relevance gate)
    rag_hits = rag_service.query(clean_goal, n_results=3, method="hybrid", user_id=user_id)
    rag_sources = sorted({h["source"] for h in rag_hits}) if rag_hits else sorted({a["evidence_ref"] for a in validated})

    # Determine version & archive previous active plan
    prev_active = WellbeingPlan.query.filter_by(
        user_id=user_id, status="active", invalidated_at=None
    ).order_by(WellbeingPlan.version.desc()).first()
    next_version = (prev_active.version + 1) if prev_active else 1
    if prev_active:
        prev_active.status = "archived"

    auto_reason = adaptation_reason
    if not auto_reason:
        reasons = []
        if fb_profile["prefer_short"]:
            reasons.append("Shortened activity durations based on prior limited-time/difficulty feedback.")
        if fb_profile["excluded_ids"]:
            reasons.append(f"Excluded {len(fb_profile['excluded_ids'])} previously declined activity(s).")
        if fb_profile["preferred_categories"]:
            reasons.append(f"Prioritized helpful categories: {', '.join(fb_profile['preferred_categories'])}.")
        auto_reason = " ".join(reasons) if reasons else "Initial personalised plan from validated catalogue and user preferences."

    explanation = {
        "user_goal": clean_goal,
        "approved_preferences": {
            "max_minutes_per_activity": clean_max,
            "limitations": lims,
            "preferred_categories": pref_cats or fb_profile["preferred_categories"],
        },
        "contributing_indicators": list(latest_ci_dict.keys()) if latest_ci_dict else [],
        "supporting_observations": (
            f"Latest check-in stress={latest_ci_dict['stress']}/10, sleep={latest_ci_dict['sleep_quality']}/10."
            if latest_ci_dict else "No check-in history used (either none recorded or analytics consent disabled)."
        ),
        "confirmed_themes_used": confirmed_themes,
        "retrieved_sources": rag_sources,
        "executed_agents": executed_agents or ["Adaptive Planning Agent"],
        "selection_method": "Transparent preference & rule-based selection from validated catalogue (non-clinical, non-RL).",
        "adaptation_reason": auto_reason,
        "memory_consent_used": allow_memory,
        "limitations": "Optional wellbeing suggestions only; not a clinical treatment plan or diagnosis.",
    }

    plan = WellbeingPlan(
        user_id=user_id,
        goal=clean_goal,
        period=clean_period,
        status="active",
        version=next_version,
        preferences_json=json.dumps({
            "max_minutes": clean_max,
            "limitations": lims,
            "preferred_categories": pref_cats,
        }),
        explanation_json=json.dumps(explanation),
        adaptation_reason=auto_reason,
    )
    db.session.add(plan)
    db.session.flush()

    for act in validated:
        db.session.add(PlanActivity(
            plan_id=plan.id,
            catalog_id=act["catalog_id"],
            title=act["title"],
            category=act["category"],
            description=act["description"],
            duration_minutes=act["duration_minutes"],
            scheduled_slot=act["scheduled_slot"],
            status="pending",
            evidence_ref=act["evidence_ref"],
        ))

    db.session.add(PlanRevision(
        plan_id=plan.id,
        user_id=user_id,
        version=next_version,
        change_summary=f"Generated v{next_version} {clean_period} plan with {len(validated)} validated activities.",
        adaptation_reason=auto_reason,
    ))
    db.session.commit()

    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="plan_generated",
        resource_type="wellbeing_plan",
        resource_id=plan.id,
        purpose=f"Generated adaptive wellbeing plan v{next_version}",
        result="success",
    )
    return plan.to_dict()


def record_activity_feedback(
    user_id: int,
    activity_id: int,
    feedback_type: str,
    reason_code: Optional[str] = None,
    notes: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Records user feedback on a PlanActivity and updates activity status without guilt or punishment."""
    act = db.session.get(PlanActivity, activity_id)
    if not act:
        return None
    plan = db.session.get(WellbeingPlan, act.plan_id)
    if not plan or plan.user_id != user_id:
        return "FORBIDDEN"

    allowed_types = ("completed", "skipped", "helpful", "not_helpful", "too_difficult", "not_suitable", "prefer_different")
    if feedback_type not in allowed_types:
        return "INVALID"

    if feedback_type == "completed":
        act.status = "completed"
        act.completed_at = _utcnow()
    elif feedback_type == "skipped":
        act.status = "skipped"
    elif feedback_type in ("not_suitable", "prefer_different"):
        act.status = "rejected"

    fb = ActivityFeedback(
        activity_id=act.id,
        user_id=user_id,
        feedback_type=feedback_type,
        reason_code=(reason_code or "").strip()[:48] or None,
        notes=(notes or "").strip()[:255] or None,
    )
    db.session.add(fb)
    db.session.commit()
    return plan.to_dict()


def invalidate_user_plans(user_id: int) -> int:
    """Invalidates cached derived plans when consent is withdrawn or source records are deleted."""
    now = _utcnow()
    rows = WellbeingPlan.query.filter_by(user_id=user_id, invalidated_at=None).all()
    for r in rows:
        r.invalidated_at = now
        if r.status == "active":
            r.status = "paused"
    if rows:
        db.session.commit()
    return len(rows)
