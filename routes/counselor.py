# routes/counselor.py
"""Routes for authorized human counselors: dashboard, patient reviews, alerts triage, and case summaries."""

from functools import wraps
from flask import Blueprint, request, jsonify, render_template, redirect, url_for, flash, abort
from flask_login import login_required, current_user
from datetime import datetime, timezone
from extensions import db
from models.user import User
from models.alert import SafetyAlert
from models.checkin import CheckIn
from models.journal import JournalEntry
from models.chat import ChatMessage
from models.case_note import CaseSummary
from models.notification import CounselorNotification
from agents.monitoring import analyze_trends, fetch_user_checkin_history, fetch_user_conversational_history
from agents.narrative_agent import synthesize_crisis_narrative
from agents.case_summary_agent import generate_case_summary
from services.privacy import can_counselor_access_patient, log_audit
from services.counselor_intel import (
    prioritize_alerts,
    get_assigned_patient_overview,
    generate_explainable_case_summary,
    submit_human_review,
)

counselor_bp = Blueprint("counselor", __name__)


def counselor_required(f):
    """Decorator ensuring only authenticated users with counselor or admin privileges can access clinical routes."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        is_api = request.path.startswith("/api/") or request.is_json
        if not current_user.is_authenticated:
            if is_api:
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("auth.login", next=request.url))
        is_auth = (
            getattr(current_user, "is_counselor", lambda: False)() or
            getattr(current_user, "is_admin", False) or
            getattr(current_user, "role", "user") in ["counselor", "admin"]
        )
        if not is_auth:
            if is_api:
                return jsonify({"error": "Forbidden: counselor authorization privileges required."}), 403
            flash("Access denied: You do not have human counselor authorization privileges.", "danger")
            return redirect(url_for("dashboard.dashboard"))
        return f(*args, **kwargs)
    return decorated_function


@counselor_bp.route("/counselor/dashboard", methods=["GET"])
@login_required
@counselor_required
def counselor_dashboard():
    """Renders the central counselor portal with unresolved alerts and patient caseload."""
    alerts = SafetyAlert.query.order_by(SafetyAlert.created_at.desc()).all()
    patients = User.query.filter(User.role == "user").order_by(User.registered_on.desc()).all()

    # Precompute statistics
    unresolved_count = sum(1 for a in alerts if getattr(a, "status", "unresolved") == "unresolved")
    in_review_count = sum(1 for a in alerts if getattr(a, "status", "unresolved") == "in_review")
    resolved_count = sum(1 for a in alerts if getattr(a, "status", "unresolved") == "resolved")

    # Patient risk summaries (routine metrics withheld unless patient granted counselor_access consent)
    patient_summaries = []
    for p in patients:
        p_alerts = [a for a in alerts if a.user_id == p.id]
        has_consent = can_counselor_access_patient(current_user.id, p.id)
        if has_consent:
            recent_checkins = fetch_user_checkin_history(p.id, limit=7)
            conv_signals = fetch_user_conversational_history(p.id, limit=7)
            trends = analyze_trends(recent_checkins, conv_signals)
            distress_val = trends.get("current_score", "N/A")
            trend_val = trends.get("trend", "stable")
            slope_val = trends.get("slope", 0.0)
        else:
            distress_val = "Withheld"
            trend_val = "consent_required"
            slope_val = None
        patient_summaries.append({
            "patient": p,
            "consent_granted": has_consent,
            "distress_score": distress_val,
            "trend": trend_val,
            "slope": slope_val,
            "alerts_count": len(p_alerts),
            "unresolved_alerts": sum(1 for a in p_alerts if getattr(a, "status", "unresolved") != "resolved")
        })

    prioritized_alerts = prioritize_alerts(current_user.id)
    assigned_overview = get_assigned_patient_overview(current_user.id)
    pending_reviews = CaseSummary.query.filter(
        CaseSummary.status.in_(["draft", "awaiting_review"])
    ).order_by(CaseSummary.created_at.desc()).limit(10).all()
    authorized_pending_reviews = [
        r.to_dict() for r in pending_reviews if can_counselor_access_patient(current_user.id, r.user_id)
    ]

    from services.handover import list_counselor_handover_requests
    is_adm = bool(getattr(current_user, "is_admin", False) or getattr(current_user, "role", "") == "admin")
    handover_requests = list_counselor_handover_requests(current_user.id, is_admin=is_adm)

    return render_template(
        "counselor/dashboard.html",
        alerts=alerts,
        patient_summaries=patient_summaries,
        unresolved_count=unresolved_count,
        in_review_count=in_review_count,
        resolved_count=resolved_count,
        prioritized_alerts=prioritized_alerts,
        assigned_overview=assigned_overview,
        authorized_pending_reviews=authorized_pending_reviews,
        handover_requests=handover_requests,
    )


@counselor_bp.route("/counselor/patient/<int:user_id>", methods=["GET"])
@login_required
@counselor_required
def patient_detail(user_id):
    """Detailed clinical review page for a specific patient (requires routine counselor_access consent)."""
    patient = User.query.get_or_404(user_id)
    if not can_counselor_access_patient(current_user.id, user_id):
        log_audit(
            actor_id=current_user.id,
            subject_id=user_id,
            action="counselor_access_denied",
            resource_type="patient_detail",
            resource_id=user_id,
            purpose="Routine patient detail view blocked without user consent",
            result="denied",
        )
        flash("Access restricted: This user has not granted routine counselor access consent.", "warning")
        abort(403)

    log_audit(
        actor_id=current_user.id,
        subject_id=user_id,
        action="counselor_view_patient",
        resource_type="patient_detail",
        resource_id=user_id,
        purpose="Counselor viewed patient wellbeing details",
        result="success",
    )
    alerts = SafetyAlert.query.filter_by(user_id=user_id).order_by(SafetyAlert.created_at.desc()).all()
    checkins = fetch_user_checkin_history(user_id, limit=20)
    conv_signals = fetch_user_conversational_history(user_id, limit=15)
    journals = JournalEntry.query.filter_by(user_id=user_id).order_by(JournalEntry.created_at.desc()).limit(10).all()
    case_summaries = CaseSummary.query.filter_by(user_id=user_id).order_by(CaseSummary.created_at.desc()).all()
    trends = analyze_trends(checkins, conv_signals)

    return render_template(
        "counselor/patient_detail.html",
        patient=patient,
        alerts=alerts,
        checkins=checkins,
        conv_signals=conv_signals,
        journals=journals,
        case_summaries=case_summaries,
        trends=trends
    )


@counselor_bp.route("/api/counselor/alert/<int:alert_id>/status", methods=["POST"])
@login_required
@counselor_required
def update_alert_status(alert_id):
    """Updates review notes and resolution status for a safety alert."""
    alert = SafetyAlert.query.get_or_404(alert_id)
    data = request.get_json() or {}

    new_status = data.get("status", "in_review")
    if new_status not in ["unresolved", "in_review", "resolved"]:
        return jsonify({"error": "Invalid status."}), 400

    alert.status = new_status
    if "counselor_notes" in data:
        alert.counselor_notes = str(data["counselor_notes"]).strip()
    alert.resolved = (new_status == "resolved")
    alert.reviewed_by = current_user.id
    alert.reviewed_at = datetime.now(timezone.utc)

    db.session.commit()
    log_audit(
        actor_id=current_user.id,
        subject_id=alert.user_id,
        action="counselor_alert_update",
        resource_type="safety_alert",
        resource_id=alert.id,
        purpose=f"Alert status updated to {new_status}",
        result="success",
    )
    return jsonify({
        "success": True,
        "message": f"Alert #{alert_id} marked as {new_status}.",
        "alert_id": alert.id,
        "status": alert.status
    }), 200


@counselor_bp.route("/api/counselor/case-summary/generate/<int:user_id>", methods=["POST"])
@login_required
@counselor_required
def api_generate_case_summary(user_id):
    """Generates an AI clinical case summary on demand for an authorized counselor."""
    patient = User.query.get(user_id)
    if not patient:
        return jsonify({"error": f"Patient #{user_id} not found."}), 404

    if not can_counselor_access_patient(current_user.id, user_id):
        log_audit(
            actor_id=current_user.id,
            subject_id=user_id,
            action="counselor_access_denied",
            resource_type="case_summary",
            resource_id=user_id,
            purpose="Case summary generation blocked without user consent",
            result="denied",
        )
        return jsonify({"error": "Patient consent is required for routine case summary generation."}), 403

    summary_data = generate_case_summary(user_id=user_id, counselor_id=current_user.id)
    log_audit(
        actor_id=current_user.id,
        subject_id=user_id,
        action="counselor_generate_summary",
        resource_type="case_summary",
        resource_id=user_id,
        purpose="Counselor generated AI-assisted case summary",
        result="success",
    )
    return jsonify(summary_data), 200


@counselor_bp.route("/api/counselor/case-summary/save", methods=["POST"])
@login_required
@counselor_required
def api_save_case_summary():
    """Saves or updates an edited/approved clinical case summary."""
    data = request.get_json() or {}
    user_id = data.get("user_id")
    if not user_id:
        return jsonify({"error": "user_id is required."}), 400

    if not can_counselor_access_patient(current_user.id, int(user_id)):
        log_audit(
            actor_id=current_user.id,
            subject_id=int(user_id),
            action="counselor_access_denied",
            resource_type="case_summary",
            purpose="Case summary save blocked without user consent",
            result="denied",
        )
        return jsonify({"error": "Patient consent is required to save case summaries."}), 403

    summary_id = data.get("id")
    if summary_id:
        record = CaseSummary.query.get(summary_id)
        if not record:
            return jsonify({"error": "Summary record not found."}), 404
    else:
        record = CaseSummary(user_id=user_id, counselor_id=current_user.id)
        db.session.add(record)

    record.title = data.get("title", f"Clinical Case Summary – Patient #{user_id}")
    record.overview = data.get("overview", "")
    record.reported_concerns = data.get("reported_concerns", "")
    record.recurring_patterns = data.get("recurring_patterns", "")
    record.changes_over_time = data.get("changes_over_time", "")
    record.historical_events = data.get("historical_events", "")
    record.risk_indicators = data.get("risk_indicators", "")
    record.recommended_review = data.get("recommended_review", "")
    record.full_content = data.get("full_content", "")
    record.counselor_edits = data.get("counselor_edits", "")
    record.status = data.get("status", "reviewed")
    record.updated_at = datetime.now(timezone.utc)

    db.session.commit()
    log_audit(
        actor_id=current_user.id,
        subject_id=int(user_id),
        action="counselor_save_summary",
        resource_type="case_summary",
        resource_id=record.id,
        purpose="Counselor saved case summary",
        result="success",
    )
    return jsonify({
        "success": True,
        "message": "Clinical case summary saved successfully.",
        "id": record.id,
        "status": record.status
    }), 200


@counselor_bp.route("/api/counselor/case-summary/<int:summary_id>", methods=["GET"])
@login_required
@counselor_required
def api_get_case_summary(summary_id):
    """Retrieves an existing saved case summary."""
    record = CaseSummary.query.get_or_404(summary_id)
    if not can_counselor_access_patient(current_user.id, record.user_id):
        log_audit(
            actor_id=current_user.id,
            subject_id=record.user_id,
            action="counselor_access_denied",
            resource_type="case_summary",
            resource_id=summary_id,
            purpose="Case summary retrieval blocked without user consent",
            result="denied",
        )
        return jsonify({"error": "Patient consent is required to view this case summary."}), 403
    log_audit(
        actor_id=current_user.id,
        subject_id=record.user_id,
        action="counselor_view_summary",
        resource_type="case_summary",
        resource_id=summary_id,
        purpose="Counselor viewed saved case summary",
        result="success",
    )
    return jsonify(record.to_dict()), 200


@counselor_bp.route("/api/counselor/narrative/<int:user_id>", methods=["POST"])
@login_required
@counselor_required
def api_get_narrative_synthesis(user_id):
    """Generates on-demand narrative synthesis across multiple entries for an authorized counselor."""
    if not can_counselor_access_patient(current_user.id, user_id):
        log_audit(
            actor_id=current_user.id,
            subject_id=user_id,
            action="counselor_access_denied",
            resource_type="narrative_synthesis",
            resource_id=user_id,
            purpose="Narrative synthesis blocked without user consent",
            result="denied",
        )
        return jsonify({"error": "Patient consent is required for routine narrative synthesis."}), 403
    synthesis = synthesize_crisis_narrative(user_id=user_id)
    log_audit(
        actor_id=current_user.id,
        subject_id=user_id,
        action="counselor_generate_narrative",
        resource_type="narrative_synthesis",
        resource_id=user_id,
        purpose="Counselor generated longitudinal narrative synthesis",
        result="success",
    )
    return jsonify(synthesis), 200


@counselor_bp.route("/api/counselor/intelligence/overview", methods=["GET"])
@login_required
@counselor_required
def api_counselor_intel_overview():
    """Returns conservative prioritised alert queue and authorised assigned-user overview."""
    return jsonify({
        "prioritized_alerts": prioritize_alerts(current_user.id),
        "assigned_patients": get_assigned_patient_overview(current_user.id),
    }), 200


@counselor_bp.route("/api/counselor/intelligence/case-summary/<int:user_id>", methods=["POST"])
@login_required
@counselor_required
def api_counselor_explainable_summary(user_id):
    """Generates an AI-assisted explainable case summary draft awaiting human review."""
    days = max(7, min((request.get_json() or {}).get("days", 30), 90))
    res = generate_explainable_case_summary(patient_id=user_id, counselor_id=current_user.id, days=days)
    if "error" in res:
        return jsonify(res), 403
    return jsonify(res), 201


@counselor_bp.route("/api/counselor/review/<int:summary_id>", methods=["POST"])
@login_required
@counselor_required
def api_counselor_hitl_review(summary_id):
    """Human-in-the-loop review, correction, approval, or rejection of an AI-assisted summary."""
    data = request.get_json() or {}
    res = submit_human_review(
        summary_id=summary_id,
        counselor_id=current_user.id,
        review_status=str(data.get("review_status", "")).strip().lower(),
        counselor_notes=data.get("counselor_notes"),
        ai_feedback=data.get("ai_feedback"),
        revised_content=data.get("revised_content"),
    )
    if "error" in res:
        return jsonify({"error": res["error"]}), res.get("code", 400)
    return jsonify(res), 200


@counselor_bp.route("/api/handover/draft", methods=["POST"])
@login_required
def api_handover_draft():
    from services.handover import build_handover_summary_draft
    data = request.get_json() or {}
    concerns = str(data.get("user_concerns", "")).strip()
    shares = data.get("selected_shares") or {"checkins": True, "themes": True, "activities": True}
    draft = build_handover_summary_draft(current_user.id, concerns, shares)
    return jsonify({"draft": draft}), 200


@counselor_bp.route("/api/handover/request", methods=["POST"])
@login_required
def api_handover_create():
    from services.handover import create_handover_request
    data = request.get_json() or {}
    try:
        rec = create_handover_request(current_user.id, data)
        return jsonify({"success": True, "handover": rec}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@counselor_bp.route("/api/handover/my-requests", methods=["GET"])
@login_required
def api_handover_my_requests():
    from models.case_note import SupportHandoverRequest
    rows = SupportHandoverRequest.query.filter_by(user_id=current_user.id).order_by(SupportHandoverRequest.created_at.desc()).all()
    return jsonify({"requests": [r.to_dict() for r in rows]}), 200


@counselor_bp.route("/api/handover/<int:req_id>/cancel", methods=["POST"])
@login_required
def api_handover_cancel(req_id):
    from services.handover import cancel_handover_request
    try:
        rec = cancel_handover_request(current_user.id, req_id)
        return jsonify({"success": True, "handover": rec}), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@counselor_bp.route("/api/counselor/handovers", methods=["GET"])
@login_required
@counselor_required
def api_counselor_handovers():
    from services.handover import list_counselor_handover_requests
    is_adm = bool(getattr(current_user, "is_admin", False) or getattr(current_user, "role", "") == "admin")
    return jsonify({"handovers": list_counselor_handover_requests(current_user.id, is_admin=is_adm)}), 200


@counselor_bp.route("/api/counselor/handovers/<int:req_id>/review", methods=["POST"])
@login_required
@counselor_required
def api_counselor_handover_review(req_id):
    from services.handover import review_handover_request
    data = request.get_json() or {}
    try:
        rec = review_handover_request(current_user.id, req_id, data)
        return jsonify({"success": True, "handover": rec}), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
