# routes/intelligence.py
"""Routes for Phase 4: Personal Wellbeing Intelligence, Emotional Patterns & Explainable AI."""

from flask import Blueprint, render_template, jsonify, request
from flask_login import login_required, current_user

from extensions import db
from models.intelligence import ConfirmedTheme, WellbeingInsight
from services.intelligence import (
    compute_wellbeing_intelligence,
    build_unified_timeline,
    invalidate_user_insights,
)
from services.privacy import log_audit

intelligence_bp = Blueprint("intelligence", __name__)


@intelligence_bp.route("/intelligence", methods=["GET"])
@login_required
def intelligence_page():
    days = max(7, min(request.args.get("days", 30, type=int), 365))
    data = compute_wellbeing_intelligence(current_user.id, days=days)
    timeline = build_unified_timeline(current_user.id, days=days)
    return render_template(
        "intelligence/intelligence.html",
        intel=data,
        timeline=timeline,
        days=days,
    )


@intelligence_bp.route("/api/intelligence/summary", methods=["GET"])
@login_required
def api_intelligence_summary():
    days = max(7, min(request.args.get("days", 30, type=int), 365))
    return jsonify(compute_wellbeing_intelligence(current_user.id, days=days)), 200


@intelligence_bp.route("/api/intelligence/timeline", methods=["GET"])
@login_required
def api_intelligence_timeline():
    days = max(1, min(request.args.get("days", 30, type=int), 365))
    source = request.args.get("source", "all")
    indicator = request.args.get("indicator", "")
    theme = request.args.get("theme", "")
    events = build_unified_timeline(
        current_user.id,
        days=days,
        source_filter=source,
        indicator_filter=indicator or None,
        theme_filter=theme or None,
    )
    return jsonify({"events": events, "count": len(events)}), 200


@intelligence_bp.route("/api/intelligence/themes/<int:theme_id>", methods=["POST"])
@login_required
def api_update_theme(theme_id):
    rec = db.session.get(ConfirmedTheme, theme_id)
    if not rec:
        return jsonify({"error": "Theme not found."}), 404
    if rec.user_id != current_user.id:
        return jsonify({"error": "Forbidden: you do not own this theme."}), 403

    data = request.get_json() or {}
    action = str(data.get("action", "")).strip().lower()
    if action not in ("confirm", "reject", "edit"):
        return jsonify({"error": "Invalid action. Use confirm, reject, or edit."}), 400

    if action == "confirm":
        rec.status = "confirmed"
    elif action == "reject":
        rec.status = "rejected"
    elif action == "edit":
        new_label = str(data.get("theme_label", "")).strip()
        if not new_label or len(new_label) > 120:
            return jsonify({"error": "Provide a valid theme_label (1-120 chars)."}), 400
        rec.theme_label = new_label
        rec.status = "confirmed"

    db.session.commit()
    invalidate_user_insights(current_user.id)
    log_audit(
        actor_id=current_user.id,
        subject_id=current_user.id,
        action=f"theme_{action}",
        resource_type="confirmed_theme",
        resource_id=rec.id,
        purpose="User reviewed AI-proposed emotional theme",
        result="success",
    )
    return jsonify({"success": True, "theme": rec.to_dict()}), 200


@intelligence_bp.route("/api/intelligence/insights/<int:insight_id>/feedback", methods=["POST"])
@login_required
def api_insight_feedback(insight_id):
    rec = db.session.get(WellbeingInsight, insight_id)
    if not rec:
        return jsonify({"error": "Insight not found."}), 404
    if rec.user_id != current_user.id:
        return jsonify({"error": "Forbidden: you do not own this insight."}), 403

    data = request.get_json() or {}
    fb = str(data.get("feedback", "")).strip().lower()
    allowed_fb = (
        "helpful", "not_helpful", "incorrect", "irrelevant", "already_tried",
        "useful", "not_useful", "corrected",
    )
    if fb not in allowed_fb:
        return jsonify({"error": f"feedback must be one of: {', '.join(allowed_fb)}."}), 400

    rec.user_feedback = fb
    if "correction" in data and data["correction"] is not None:
        rec.user_correction = str(data["correction"]).strip()[:500]
    db.session.commit()
    if fb in ("not_helpful", "not_useful", "incorrect", "irrelevant", "already_tried", "corrected"):
        invalidate_user_insights(current_user.id)
    return jsonify({"success": True, "insight": rec.to_dict()}), 200
