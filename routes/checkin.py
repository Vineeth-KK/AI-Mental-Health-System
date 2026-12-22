# routes/checkin.py
"""Routes for daily mental health check-ins."""

from flask import Blueprint, request, jsonify, render_template
from flask_login import login_required, current_user
from extensions import db
from models.checkin import CheckIn
from agents.distress import calculate_distress_score
from agents.orchestrator import orchestrator

checkin_bp = Blueprint("checkin", __name__)

@checkin_bp.route("/checkin", methods=["GET"])
@login_required
def checkin_page():
    """Renders the interactive check-in web page."""
    recent_checkins = (
        CheckIn.query.filter_by(user_id=current_user.id)
        .order_by(CheckIn.timestamp.desc())
        .limit(10)
        .all()
    )
    return render_template("checkin/checkin.html", recent_checkins=recent_checkins)

@checkin_bp.route("/api/checkin", methods=["POST"])
@login_required
def create_checkin():
    """API endpoint to record check-in and run multi-agent evaluation."""
    data = request.get_json()
    required_fields = ["mood", "anxiety", "stress", "sleep_quality", "isolation_score"]
    if not data or not all(f in data for f in required_fields):
        return jsonify({"error": "Missing required fields"}), 400

    try:
        mood = int(data["mood"])
        anxiety = int(data["anxiety"])
        stress = int(data["stress"])
        sleep_quality = int(data["sleep_quality"])
        isolation_score = int(data["isolation_score"])
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid metric values. Must be integers between 1 and 10."}), 400

    for name, val in [
        ("mood", mood),
        ("anxiety", anxiety),
        ("stress", stress),
        ("sleep_quality", sleep_quality),
        ("isolation_score", isolation_score),
    ]:
        if val < 1 or val > 10:
            return jsonify({"error": f"Invalid {name} value ({val}). Must be an integer between 1 and 10."}), 400

    # Calculate deterministic distress score
    score, level, breakdown = calculate_distress_score(mood, anxiety, stress, isolation_score, sleep_quality)

    checkin = CheckIn(
        user_id=current_user.id,
        mood=mood,
        anxiety=anxiety,
        stress=stress,
        sleep_quality=sleep_quality,
        isolation_score=isolation_score,
        distress_score=score,
        distress_level=level
    )
    db.session.add(checkin)
    db.session.commit()

    # Invoke Multi-Agent Workflow via Orchestrator
    agent_result = orchestrator.handle_checkin(
        user_id=current_user.id,
        user_name=current_user.username,
        checkin_data={
            "mood": mood,
            "anxiety": anxiety,
            "stress": stress,
            "sleep_quality": sleep_quality,
            "isolation_score": isolation_score,
            "distress_score": score,
            "distress_level": level
        }
    )

    # Build genuine runtime multi-agent evaluation summary from actual LangGraph execution trace
    trend_info = agent_result.get("trend_analysis", {})
    recs = agent_result.get("recommendations", [])
    is_override = agent_result.get("priority_override", False)
    safety_info = agent_result.get("safety_alert", {})
    raw_trace = agent_result.get("execution_trace", [])
    completed_agents = agent_result.get("completed_agents", [])
    failed_agents = agent_result.get("failed_agents", [])
    skipped_agents = agent_result.get("skipped_agents", [])

    eval_trace = [
        {
            "agent": item.get("agent_name", "Agent"),
            "status": item.get("status", "completed"),
            "duration_ms": item.get("duration_ms", 0.0),
            "contribution": item.get("summary", ""),
            "validation_status": item.get("validation_status", "valid"),
        }
        for item in raw_trace
    ]

    multi_agent_eval = {
        "status": "completed",
        "request_id": agent_result.get("request_id"),
        "intent": agent_result.get("intent", "checkin_analysis"),
        "total_agents": len(eval_trace),
        "successful_agents": len([t for t in eval_trace if t["status"] == "completed"]),
        "completed_agents": completed_agents,
        "skipped_agents": skipped_agents,
        "failed_agents": failed_agents,
        "total_duration_ms": agent_result.get("total_duration_ms", 0.0),
        "trace": eval_trace,
        "distress_score": score,
        "distress_level": level,
        "trajectory": trend_info.get("trend", "stable"),
        "slope": trend_info.get("slope", 0.0),
        "exercises_count": len(recs),
    }

    return jsonify({
        "message": "Check-in recorded and evaluated",
        "id": checkin.id,
        "distress_score": score,
        "distress_level": level,
        "distress_breakdown": breakdown,
        "trend_analysis": trend_info,
        "recommendations": recs,
        "safety_alert": safety_info,
        "priority_override": is_override,
        "response": agent_result.get("response", ""),
        "multi_agent_evaluation": multi_agent_eval,
        "agent_activity": multi_agent_eval,
    }), 201

@checkin_bp.route("/api/checkins", methods=["GET"])
@login_required
def list_checkins():
    """API endpoint to list user's historical check-ins."""
    checks = (
        CheckIn.query.filter_by(user_id=current_user.id)
        .order_by(CheckIn.timestamp.desc())
        .limit(30)
        .all()
    )
    result = [
        {
            "id": c.id,
            "mood": c.mood,
            "anxiety": c.anxiety,
            "stress": c.stress,
            "sleep_quality": c.sleep_quality,
            "isolation_score": c.isolation_score,
            "distress_score": c.distress_score,
            "distress_level": c.distress_level,
            "timestamp": c.timestamp.isoformat() if c.timestamp else "",
        }
        for c in checks
    ]
    return jsonify(result), 200
