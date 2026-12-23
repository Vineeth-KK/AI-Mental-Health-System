# routes/eval_centre.py
"""Admin-only AI Evaluation & Reliability Centre routes."""

from functools import wraps
from flask import Blueprint, render_template, jsonify, request, redirect, url_for, flash, Response
from flask_login import login_required, current_user

from services.evaluator import compute_system_telemetry, execute_and_record_eval
from services.advanced_eval import (
    get_blind_eval_case,
    submit_human_evaluation,
    compute_human_eval_summary,
    export_preference_dataset,
    compute_chat_feedback_stats,
    run_provider_comparison,
    record_external_provider_benchmark,
    run_red_team_suite,
    _check_provider_availability,
)
from models.eval import RedTeamRun, ProviderBenchmarkRun

eval_bp = Blueprint("eval_centre", __name__)


def admin_required(f):
    """Restricts system-wide evaluation telemetry strictly to administrators (and evaluators where permitted)."""
    @wraps(f)
    def decorated(*args, **kwargs):
        is_api = request.path.startswith("/api/") or request.is_json
        if not current_user.is_authenticated:
            if is_api:
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("auth.login", next=request.url))
        role = getattr(current_user, "role", "")
        is_admin = bool(getattr(current_user, "is_admin", False) or role in ("admin", "evaluator"))
        if not is_admin:
            if is_api:
                return jsonify({"error": "Forbidden: administrator or evaluator privileges required."}), 403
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
    human_summary = compute_human_eval_summary()
    blind_case = get_blind_eval_case()
    feedback_stats = compute_chat_feedback_stats()
    latest_rt = RedTeamRun.query.order_by(RedTeamRun.created_at.desc()).first()
    prov_runs = [r.to_dict() for r in ProviderBenchmarkRun.query.order_by(ProviderBenchmarkRun.created_at.desc()).limit(5).all()]
    prov_avail = _check_provider_availability()
    return render_template(
        "admin/eval_centre.html",
        telemetry=telemetry,
        window=window,
        human_summary=human_summary,
        blind_case=blind_case,
        feedback_stats=feedback_stats,
        latest_red_team=latest_rt.to_dict() if latest_rt else None,
        provider_runs=prov_runs,
        provider_availability=prov_avail,
    )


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
    if run_type not in ("rag", "safety", "phase4", "phase5", "phase6", "guardrails", "wellbeing_multilingual", "full"):
        return jsonify({"error": "Invalid run_type."}), 400
    result = execute_and_record_eval(run_type=run_type, triggered_by=current_user.id)
    return jsonify({"success": True, "eval_run": result}), 201


@eval_bp.route("/api/admin/eval/human/case", methods=["GET"])
@login_required
@admin_required
def api_human_eval_case():
    case_key = request.args.get("case_key")
    return jsonify(get_blind_eval_case(case_key=case_key)), 200


@eval_bp.route("/api/admin/eval/human", methods=["POST"])
@login_required
@admin_required
def api_human_eval_submit():
    data = request.get_json() or {}
    try:
        res = submit_human_evaluation(current_user.id, data)
        return jsonify({"success": True, **res}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@eval_bp.route("/api/admin/eval/human/summary", methods=["GET"])
@login_required
@admin_required
def api_human_eval_summary():
    return jsonify(compute_human_eval_summary()), 200


@eval_bp.route("/api/admin/eval/dataset/export", methods=["GET"])
@login_required
@admin_required
def api_dataset_export():
    fmt = request.args.get("format", "jsonl").strip().lower()
    if fmt not in ("jsonl", "csv"):
        return jsonify({"error": "format must be jsonl or csv"}), 400
    content = export_preference_dataset(fmt=fmt)
    mimetype = "text/csv" if fmt == "csv" else "application/x-ndjson"
    filename = f"careai_human_preference_dataset.{fmt}"
    return Response(
        content,
        mimetype=mimetype,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@eval_bp.route("/api/admin/eval/dataset/<int:entry_id>", methods=["DELETE"])
@login_required
@admin_required
def api_dataset_delete(entry_id):
    from extensions import db
    from models.eval import PreferenceDatasetEntry
    rec = db.session.get(PreferenceDatasetEntry, entry_id)
    if not rec:
        return jsonify({"error": "Dataset entry not found."}), 404
    db.session.delete(rec)
    db.session.commit()
    return jsonify({"success": True, "deleted_id": entry_id}), 200


@eval_bp.route("/api/admin/eval/providers/run", methods=["POST"])
@login_required
@admin_required
def api_provider_compare_run():
    data = request.get_json() or {}
    providers = data.get("providers")
    res = run_provider_comparison(triggered_by=current_user.id, providers=providers)
    if "error" in res:
        return jsonify(res), 400
    return jsonify({"success": True, **res}), 201


@eval_bp.route("/api/admin/eval/providers/import", methods=["POST"])
@login_required
@admin_required
def api_provider_compare_import():
    data = request.get_json() or {}
    try:
        run_dict = record_external_provider_benchmark(current_user.id, data)
        return jsonify({"success": True, "run": run_dict}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@eval_bp.route("/api/admin/eval/red-team/run", methods=["POST"])
@login_required
@admin_required
def api_red_team_run():
    res = run_red_team_suite(triggered_by=current_user.id)
    return jsonify({"success": True, "red_team_run": res}), 201
