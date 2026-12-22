# routes/eval_centre.py
"""Admin-only AI Evaluation & Reliability Centre routes."""

from functools import wraps
from flask import Blueprint, render_template, jsonify, request, redirect, url_for, flash
from flask_login import login_required, current_user

from services.evaluator import compute_system_telemetry, execute_and_record_eval

eval_bp = Blueprint("eval_centre", __name__)


def admin_required(f):
    """Restricts system-wide evaluation telemetry strictly to administrators."""
    @wraps(f)
    def decorated(*args, **kwargs):
        is_api = request.path.startswith("/api/") or request.is_json
        if not current_user.is_authenticated:
            if is_api:
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("auth.login", next=request.url))
        is_admin = bool(getattr(current_user, "is_admin", False) or getattr(current_user, "role", "") == "admin")
        if not is_admin:
            if is_api:
                return jsonify({"error": "Forbidden: administrator privileges required."}), 403
            flash("Access denied: AI Evaluation & Reliability Centre requires administrator privileges.", "danger")
            return redirect(url_for("dashboard.dashboard"))
        return f(*args, **kwargs)
    return decorated


@eval_bp.route("/admin/eval-centre", methods=["GET"])
@login_required
@admin_required
def eval_dashboard():
    window = request.args.get("window", "7d")
    if window not in ("24h", "7d", "30d", "all"):
        window = "7d"
    telemetry = compute_system_telemetry(window=window)
    return render_template("admin/eval_centre.html", telemetry=telemetry, window=window)


@eval_bp.route("/api/admin/eval/metrics", methods=["GET"])
@login_required
@admin_required
def api_eval_metrics():
    window = request.args.get("window", "7d")
    if window not in ("24h", "7d", "30d", "all"):
        window = "7d"
    return jsonify(compute_system_telemetry(window=window)), 200


@eval_bp.route("/api/admin/eval/run", methods=["POST"])
@login_required
@admin_required
def api_eval_run():
    data = request.get_json() or {}
    run_type = str(data.get("run_type", "full")).strip().lower()
    if run_type not in ("rag", "safety", "phase4", "phase5", "phase6", "full"):
        return jsonify({"error": "Invalid run_type. Allowed: rag, safety, phase4, phase5, phase6, full."}), 400
    result = execute_and_record_eval(run_type=run_type, triggered_by=current_user.id)
    return jsonify({"success": True, "eval_run": result}), 201
