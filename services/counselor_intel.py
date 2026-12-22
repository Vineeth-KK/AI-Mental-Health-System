# services/counselor_intel.py
"""Phase 5: Advanced Counselor Intelligence, Explainable Alert Prioritisation,
and Human-in-the-Loop (HITL) Case Summary Review Workflow.
Strictly enforces role, assignment/scope, and routine user consent; never auto-approves AI drafts.
"""

import json
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

from extensions import db
from models.user import User
from models.alert import SafetyAlert
from models.checkin import CheckIn
from models.case_note import CaseSummary
from models.intelligence import ConfirmedTheme
from models.planning import WellbeingPlan, CounselorReview
from services.privacy import can_counselor_access_patient, has_consent, log_audit
from services.intelligence import compute_wellbeing_intelligence

logger = logging.getLogger(__name__)

SEVERITY_BASE_WEIGHT = {
    "critical": 100,
    "high": 75,
    "moderate": 45,
    "low": 20,
}


def prioritize_alerts(counselor_id: int) -> List[Dict[str, Any]]:
    """Conservative, transparent rule-based alert prioritisation queue.
    Never suppresses alerts on missing data/plan completion; never treats inactivity as crisis.
    """
    alerts = SafetyAlert.query.order_by(SafetyAlert.created_at.desc()).all()
    now = datetime.now(timezone.utc)
    queue: List[Dict[str, Any]] = []

    for a in alerts:
        sev = (getattr(a, "risk_level", None) or getattr(a, "severity", None) or "moderate").lower()
        base = SEVERITY_BASE_WEIGHT.get(sev, 40)
        status = getattr(a, "status", "unresolved") or "unresolved"
        status_boost = 30 if status == "unresolved" else (10 if status == "in_review" else -50)

        created = a.created_at
        if created and created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        age_hours = round(((now - created).total_seconds() / 3600.0), 1) if created else 0.0

        # Only enrich with routine wellbeing note if counselor is authorized & patient consented
        authorized_routine = can_counselor_access_patient(counselor_id, a.user_id)
        evidence_note = "Minimum-necessary safety alert record."
        if authorized_routine:
            evidence_note = "Routine consent granted; recent check-in trends available in patient view."

        priority_score = max(0, base + status_boost)
        reason = f"Severity '{sev}' (+{base}), status '{status}' ({status_boost:+d}); age {age_hours}h."

        queue.append({
            "alert_id": a.id,
            "user_id": a.user_id,
            "category": sev,
            "status": status,
            "priority_score": priority_score,
            "created_at": a.created_at.isoformat() if a.created_at else None,
            "age_hours": age_hours,
            "reason": reason,
            "supporting_evidence": evidence_note,
            "limitations": "Rule-based triage queue only; human counselor review is required.",
            "routine_access_authorized": authorized_routine,
        })

    queue.sort(key=lambda x: (x["priority_score"], x["age_hours"]), reverse=True)
    return queue


def get_assigned_patient_overview(counselor_id: int) -> List[Dict[str, Any]]:
    """Returns overview strictly for users where counselor has legitimate routine access."""
    patients = User.query.filter(User.role == "user").order_by(User.registered_on.desc()).all()
    overview = []
    for p in patients:
        if not can_counselor_access_patient(counselor_id, p.id):
            continue
        checkins = CheckIn.query.filter_by(user_id=p.id).order_by(CheckIn.timestamp.desc()).limit(14).all()
        alerts_open = SafetyAlert.query.filter(
            SafetyAlert.user_id == p.id, SafetyAlert.status != "resolved"
        ).count()
        active_plan = WellbeingPlan.query.filter_by(
            user_id=p.id, status="active", invalidated_at=None
        ).first()
        latest_review = CounselorReview.query.filter_by(patient_id=p.id).order_by(CounselorReview.updated_at.desc()).first()

        overview.append({
            "user_id": p.id,
            "username": p.username,
            "checkin_count_14d": len(checkins),
            "latest_mood": checkins[0].mood if checkins else None,
            "latest_stress": checkins[0].stress if checkins else None,
            "open_alerts": alerts_open,
            "plan_progress_pct": active_plan.to_dict()["progress_pct"] if active_plan else None,
            "latest_review_status": latest_review.review_status if latest_review else "none",
        })
    return overview


def generate_explainable_case_summary(patient_id: int, counselor_id: int, days: int = 30) -> Dict[str, Any]:
    """Generates an AI-assisted CaseSummary draft clearly separating measured facts,
    user-confirmed themes, missing data, and limitations. Never auto-approves.
    """
    if not can_counselor_access_patient(counselor_id, patient_id):
        log_audit(
            actor_id=counselor_id,
            subject_id=patient_id,
            action="case_summary_denied",
            resource_type="case_summary",
            purpose="Unauthorized explainable case summary attempt",
            result="denied",
        )
        return {"error": "Forbidden: patient consent or counselor assignment scope is required."}

    intel = compute_wellbeing_intelligence(patient_id, days=days)
    analytics = intel.get("analytics", {})
    r7 = analytics.get("rolling_7d", {})
    confirmed_themes = [t["theme_label"] for t in intel.get("themes", []) if t.get("status") == "confirmed"]
    open_alerts = SafetyAlert.query.filter_by(user_id=patient_id).order_by(SafetyAlert.created_at.desc()).limit(5).all()
    active_plan = WellbeingPlan.query.filter_by(user_id=patient_id, status="active", invalidated_at=None).first()
    prior_reviews = CounselorReview.query.filter_by(patient_id=patient_id).order_by(CounselorReview.created_at.desc()).limit(3).all()

    measured_str = (
        f"Observation window: {days}d ({analytics.get('days_observed', 0)} active check-in days). "
        f"7d average mood={r7.get('mood', 'N/A')}/10, stress={r7.get('stress', 'N/A')}/10, "
        f"sleep={r7.get('sleep_quality', 'N/A')}/10."
    )
    themes_str = ", ".join(confirmed_themes) if confirmed_themes else "No user-confirmed themes recorded."
    plan_str = (
        f"Active plan v{active_plan.version} ({active_plan.to_dict()['progress_pct']}% completed)."
        if active_plan else "No active wellbeing plan."
    )
    alerts_str = f"{len(open_alerts)} recent safety alert(s) on file."
    missing_str = "Raw private journals and chat transcripts are omitted for data minimisation."
    limitations_str = (
        "AI-assisted draft requiring human counselor review. Non-diagnostic summary; "
        "does not establish clinical diagnoses or treatment prescriptions."
    )

    full_text = (
        f"[AI-ASSISTED DRAFT — REQUIRES HUMAN REVIEW]\n"
        f"Measured Observations: {measured_str}\n"
        f"User-Confirmed Themes: {themes_str}\n"
        f"Wellbeing Plan Progress: {plan_str}\n"
        f"Safety Alerts: {alerts_str}\n"
        f"Missing Information: {missing_str}\n"
        f"Limitations: {limitations_str}"
    )

    summary = CaseSummary(
        user_id=patient_id,
        counselor_id=counselor_id,
        title=f"Explainable Case Draft ({days}d Window)",
        overview=measured_str,
        reported_concerns=themes_str,
        recurring_patterns=themes_str,
        changes_over_time=json.dumps(analytics.get("weekly_comparison", {})),
        historical_events=f"Prior counselor reviews: {len(prior_reviews)}",
        risk_indicators=alerts_str,
        recommended_review="Awaiting authorised human counselor review, correction, or approval.",
        full_content=full_text,
        status="awaiting_review",
    )
    db.session.add(summary)
    db.session.flush()

    review = CounselorReview(
        case_summary_id=summary.id,
        patient_id=patient_id,
        counselor_id=counselor_id,
        review_status="awaiting_review",
        original_snapshot=full_text,
    )
    db.session.add(review)
    db.session.commit()

    log_audit(
        actor_id=counselor_id,
        subject_id=patient_id,
        action="explainable_case_draft_generated",
        resource_type="case_summary",
        resource_id=summary.id,
        purpose="Generated AI-assisted explainable case draft awaiting human review",
        result="success",
    )
    return {
        "summary": summary.to_dict(),
        "review": review.to_dict(),
        "sections": {
            "measured_observations": measured_str,
            "user_confirmed_themes": themes_str,
            "plan_progress": plan_str,
            "safety_alerts": alerts_str,
            "missing_information": missing_str,
            "limitations": limitations_str,
        },
    }


def submit_human_review(
    summary_id: int,
    counselor_id: int,
    review_status: str,
    counselor_notes: Optional[str] = None,
    ai_feedback: Optional[str] = None,
    revised_content: Optional[str] = None,
) -> Dict[str, Any]:
    """Records explicit human-in-the-loop review/correction/approval/rejection."""
    allowed = ("reviewed", "corrected", "approved", "rejected")
    if review_status not in allowed:
        return {"error": f"Invalid review_status. Allowed: {', '.join(allowed)}.", "code": 400}

    summary = db.session.get(CaseSummary, summary_id)
    if not summary:
        return {"error": "Case summary not found.", "code": 404}

    if not can_counselor_access_patient(counselor_id, summary.user_id):
        log_audit(
            actor_id=counselor_id,
            subject_id=summary.user_id,
            action="case_review_denied",
            resource_type="case_summary",
            resource_id=summary_id,
            purpose="Unauthorized HITL review attempt",
            result="denied",
        )
        return {"error": "Forbidden: patient consent or counselor assignment scope is required.", "code": 403}

    summary.status = review_status
    if revised_content:
        summary.counselor_edits = revised_content

    rev = CounselorReview.query.filter_by(case_summary_id=summary_id).order_by(CounselorReview.created_at.desc()).first()
    if not rev:
        rev = CounselorReview(
            case_summary_id=summary_id,
            patient_id=summary.user_id,
            counselor_id=counselor_id,
            original_snapshot=summary.full_content,
        )
        db.session.add(rev)

    rev.counselor_id = counselor_id
    rev.review_status = review_status
    rev.counselor_notes = counselor_notes
    rev.ai_feedback = ai_feedback if ai_feedback in ("accurate", "needs_correction", "unsupported") else None
    if revised_content:
        rev.revised_snapshot = revised_content
    db.session.commit()

    log_audit(
        actor_id=counselor_id,
        subject_id=summary.user_id,
        action=f"case_review_{review_status}",
        resource_type="counselor_review",
        resource_id=rev.id,
        purpose="Human counselor reviewed AI-assisted case summary",
        result="success",
    )
    return {"success": True, "summary": summary.to_dict(), "review": rev.to_dict()}
