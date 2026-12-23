"""Voluntary, consent-based AI-to-Human Handover Service.
Never automatically shares complete private conversations or journal entries.
Requires explicit user review, editing, and approval before counselors can view a request.
"""

import json
from typing import Dict, Any, List, Optional
from extensions import db
from models.case_note import SupportHandoverRequest
from models.checkin import CheckIn
from models.intelligence import ConfirmedTheme
from models.planning import WellbeingPlan
from services.privacy import log_audit, can_counselor_access_patient


def build_handover_summary_draft(user_id: int, concerns: str, selected_shares: Dict[str, bool]) -> str:
    """Builds a user-editable, non-diagnostic summary strictly from selected share categories."""
    lines: List[str] = [
        f"User-Stated Concerns: {concerns.strip() or 'Not specified'}",
    ]
    if selected_shares.get("checkins"):
        checks = CheckIn.query.filter_by(user_id=user_id).order_by(CheckIn.timestamp.desc()).limit(5).all()
        if checks:
            avg_mood = round(sum(c.mood for c in checks) / len(checks), 1)
            avg_stress = round(sum(c.stress for c in checks) / len(checks), 1)
            avg_sleep = round(sum(c.sleep_quality for c in checks) / len(checks), 1)
            lines.append(f"Recent Wellbeing Indicators ({len(checks)} check-ins): Avg Mood {avg_mood}/10, Avg Stress {avg_stress}/10, Avg Sleep {avg_sleep}/10.")
        else:
            lines.append("Recent Wellbeing Indicators: No check-ins available.")

    if selected_shares.get("themes"):
        themes = ConfirmedTheme.query.filter_by(user_id=user_id, status="confirmed").all()
        if themes:
            lines.append("Confirmed Emotional Patterns: " + ", ".join(t.theme_label for t in themes[:5]) + ".")
        else:
            lines.append("Confirmed Emotional Patterns: None confirmed.")

    if selected_shares.get("activities"):
        plan = WellbeingPlan.query.filter_by(user_id=user_id, status="active", invalidated_at=None).order_by(WellbeingPlan.updated_at.desc()).first()
        if plan:
            p = plan.to_dict()
            lines.append(f"Supportive Activities Progress: {p.get('completed_count', 0)}/{p.get('total_count', 0)} completed ({p.get('progress_pct', 0)}%).")

    lines.append("Limitations: Non-diagnostic self-reported wellbeing summary. Complete private chats and journals are NOT included. Counselor availability is not guaranteed; urgent crisis resources remain independent.")
    return "\n".join(lines)


def create_handover_request(user_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    concerns = str(payload.get("user_concerns", "")).strip()
    if not concerns:
        raise ValueError("Please describe the concerns you would like human support with.")
    if not bool(payload.get("user_approved_share")):
        raise ValueError("Explicit approval is required before sharing your summary with a counselor.")

    selected_shares = payload.get("selected_shares") or {"checkins": True, "themes": True, "activities": True}
    ai_draft = build_handover_summary_draft(user_id, concerns, selected_shares)
    edited = str(payload.get("user_edited_summary") or ai_draft).strip()

    rec = SupportHandoverRequest(
        user_id=user_id,
        status="awaiting_review",
        user_concerns=concerns[:1500],
        selected_shares_json=json.dumps(selected_shares),
        ai_summary_draft=ai_draft,
        user_edited_summary=edited[:3000],
        user_approved_share=True,
    )
    db.session.add(rec)
    db.session.commit()
    log_audit(
        actor_id=user_id, subject_id=user_id, action="handover_request_created",
        resource_type="support_handover", resource_id=rec.id,
        purpose="User explicitly approved voluntary AI-to-human handover summary", result="success",
    )
    return rec.to_dict()


def cancel_handover_request(user_id: int, req_id: int) -> Dict[str, Any]:
    rec = db.session.get(SupportHandoverRequest, req_id)
    if not rec or rec.user_id != user_id:
        raise ValueError("Handover request not found.")
    if rec.status in ("completed", "cancelled"):
        raise ValueError(f"Cannot cancel request in status '{rec.status}'.")
    rec.status = "cancelled"
    db.session.commit()
    log_audit(
        actor_id=user_id, subject_id=user_id, action="handover_request_cancelled",
        resource_type="support_handover", resource_id=rec.id,
        purpose="User cancelled pending handover request", result="success",
    )
    return rec.to_dict()


def list_counselor_handover_requests(counselor_id: int, is_admin: bool = False) -> List[Dict[str, Any]]:
    rows = SupportHandoverRequest.query.filter(
        SupportHandoverRequest.user_approved_share.is_(True),
        SupportHandoverRequest.status != "cancelled",
    ).order_by(SupportHandoverRequest.created_at.desc()).all()
    out = []
    for r in rows:
        if is_admin or can_counselor_access_patient(counselor_id, r.user_id) or r.user_approved_share:
            out.append(r.to_dict())
    return out


def review_handover_request(counselor_id: int, req_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    rec = db.session.get(SupportHandoverRequest, req_id)
    if not rec or not rec.user_approved_share or rec.status == "cancelled":
        raise ValueError("Consented handover request not found.")
    decision = str(payload.get("decision", "")).strip().lower()
    if decision in ("accepted", "declined"):
        rec.counselor_decision = decision
    new_status = str(payload.get("status", "")).strip().lower()
    allowed_statuses = ("submitted", "awaiting_review", "accepted", "under_review", "completed")
    if new_status in allowed_statuses:
        rec.status = new_status
    elif decision == "accepted" and rec.status == "awaiting_review":
        rec.status = "accepted"
    if "counselor_feedback" in payload and payload["counselor_feedback"] is not None:
        rec.counselor_feedback = str(payload["counselor_feedback"]).strip()[:1000]
    if "counselor_correction" in payload and payload["counselor_correction"] is not None:
        rec.counselor_correction = str(payload["counselor_correction"]).strip()[:1000]
    rec.counselor_id = counselor_id
    db.session.commit()
    log_audit(
        actor_id=counselor_id, subject_id=rec.user_id, action="handover_request_reviewed",
        resource_type="support_handover", resource_id=rec.id,
        purpose=f"Counselor updated handover status={rec.status}, decision={rec.counselor_decision}", result="success",
    )
    return rec.to_dict()
