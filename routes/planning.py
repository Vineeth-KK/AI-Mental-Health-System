# routes/planning.py
"""Routes for Phase 5: My Wellbeing Plan (Adaptive Wellbeing Action Plans)."""

from flask import Blueprint, render_template, jsonify, request
from flask_login import login_required, current_user

from extensions import db
from models.planning import WellbeingPlan
from agents.orchestrator import orchestrator
from services.planning import ACTIVITY_CATALOG, generate_or_adapt_plan, record_activity_feedback
from services.privacy import log_audit

planning_bp = Blueprint("planning", __name__)


@planning_bp.route("/plan", methods=["GET"])
@login_required
def plan_page():
    active = WellbeingPlan.query.filter_by(
        user_id=current_user.id, invalidated_at=None
    ).filter(WellbeingPlan.status.in_(["active", "paused"])).order_by(WellbeingPlan.version.desc()).first()
    history = WellbeingPlan.query.filter_by(
        user_id=current_user.id
    ).order_by(WellbeingPlan.created_at.desc()).limit(10).all()
    categories = sorted({v["category"] for v in ACTIVITY_CATALOG.values()})
    return render_template(
        "planning/plan.html",
        plan=active.to_dict() if active else None,
        history=[h.to_dict() for h in history],
        categories=categories,
    )


@planning_bp.route("/api/plan/current", methods=["GET"])
@login_required
def api_plan_current():
    active = WellbeingPlan.query.filter_by(
        user_id=current_user.id, invalidated_at=None
    ).filter(WellbeingPlan.status.in_(["active", "paused"])).order_by(WellbeingPlan.version.desc()).first()
    return jsonify({"plan": active.to_dict() if active else None}), 200


@planning_bp.route("/api/plan/generate", methods=["POST"])
@login_required
def api_plan_generate():
    data = request.get_json() or {}
    goal = str(data.get("goal", "Build steady daily calm and restorative rest")).strip()
    period = str(data.get("period", "daily")).strip().lower()
    max_minutes = data.get("max_minutes", 15)
    limitations = data.get("limitations") or []
    preferred_categories = data.get("preferred_categories") or []

    res = orchestrator.handle_wellbeing_plan(
        user_id=current_user.id,
        user_name=current_user.username,
        planning_request={
            "goal": goal,
            "period": period,
            "max_minutes": max_minutes,
            "limitations": limitations,
            "preferred_categories": preferred_categories,
        },
    )
    if res.get("priority_override"):
        return jsonify({
            "success": True,
            "priority_override": True,
            "safety_message": res.get("response"),
            "plan": None,
        }), 200

    plan = res.get("wellbeing_plan")
    if not plan:
        plan = generate_or_adapt_plan(
            user_id=current_user.id,
            goal=goal,
            period=period,
            max_minutes=max_minutes,
            limitations=limitations,
            preferred_categories=preferred_categories,
        )
    return jsonify({"success": True, "plan": plan, "execution_trace": res.get("execution_trace", [])}), 201


@planning_bp.route("/api/plan/status", methods=["POST"])
@login_required
def api_plan_status():
    data = request.get_json() or {}
    plan_id = data.get("plan_id")
    new_status = str(data.get("status", "")).strip().lower()
    if new_status not in ("active", "paused", "discontinued"):
        return jsonify({"error": "Invalid status. Allowed: active, paused, discontinued."}), 400

    plan = db.session.get(WellbeingPlan, plan_id)
    if not plan:
        return jsonify({"error": "Plan not found."}), 404
    if plan.user_id != current_user.id:
        return jsonify({"error": "Forbidden: you do not own this plan."}), 403

    plan.status = new_status
    db.session.commit()
    log_audit(
        actor_id=current_user.id,
        subject_id=current_user.id,
        action=f"plan_{new_status}",
        resource_type="wellbeing_plan",
        resource_id=plan.id,
        purpose=f"User changed wellbeing plan status to {new_status}",
        result="success",
    )
    return jsonify({"success": True, "plan": plan.to_dict()}), 200


@planning_bp.route("/api/plan/activity/<int:activity_id>/feedback", methods=["POST"])
@login_required
def api_activity_feedback(activity_id):
    data = request.get_json() or {}
    fb_type = str(data.get("feedback_type", "")).strip().lower()
    reason_code = data.get("reason_code")
    notes = data.get("notes")

    out = record_activity_feedback(
        user_id=current_user.id,
        activity_id=activity_id,
        feedback_type=fb_type,
        reason_code=reason_code,
        notes=notes,
    )
    if out is None:
        return jsonify({"error": "Activity not found."}), 404
    if out == "FORBIDDEN":
        return jsonify({"error": "Forbidden: you do not own this activity."}), 403
    if out == "INVALID":
        return jsonify({"error": "Invalid feedback_type."}), 400
    return jsonify({"success": True, "plan": out}), 200
