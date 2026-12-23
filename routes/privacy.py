# routes/privacy.py
"""Routes for the Privacy & Data Control Centre."""

import json
import logging
from flask import Blueprint, render_template, request, jsonify, Response
from flask_login import login_required, current_user

from extensions import db
from models.checkin import CheckIn
from models.journal import JournalEntry
from models.chat import ChatMessage
from models.privacy import AuditLog
from services.ai_provider import ai_provider
from services.privacy import (
    get_user_consents,
    set_user_consent,
    get_retention_policy,
    update_retention_policy,
    build_user_export,
    delete_user_journal,
    delete_user_chat_messages,
    log_audit,
)

logger = logging.getLogger(__name__)
privacy_bp = Blueprint("privacy", __name__)


@privacy_bp.route("/privacy", methods=["GET"])
@login_required
def privacy_centre():
    """Renders the Privacy & Data Control Centre."""
    checkins_count = CheckIn.query.filter_by(user_id=current_user.id).count()
    journals = (
        JournalEntry.query.filter_by(user_id=current_user.id)
        .order_by(JournalEntry.created_at.desc())
        .limit(50)
        .all()
    )
    chats = (
        ChatMessage.query.filter_by(user_id=current_user.id)
        .order_by(ChatMessage.timestamp.desc())
        .limit(50)
        .all()
    )
    total_chats = ChatMessage.query.filter_by(user_id=current_user.id).count()
    total_journals = JournalEntry.query.filter_by(user_id=current_user.id).count()

    consents = get_user_consents(current_user.id)
    retention = get_retention_policy(current_user.id)
    audit_logs = (
        AuditLog.query.filter(
            (AuditLog.subject_id == current_user.id) | (AuditLog.actor_id == current_user.id)
        )
        .order_by(AuditLog.created_at.desc())
        .limit(50)
        .all()
    )
    ai_status = ai_provider.get_status(check_live=False)
    from models.case_note import SupportHandoverRequest
    my_handovers = [
        h.to_dict() for h in SupportHandoverRequest.query.filter_by(user_id=current_user.id).order_by(SupportHandoverRequest.created_at.desc()).all()
    ]

    return render_template(
        "privacy/privacy.html",
        checkins_count=checkins_count,
        total_journals=total_journals,
        total_chats=total_chats,
        journals=journals,
        chats=chats,
        consents=consents,
        retention=retention,
        audit_logs=audit_logs,
        ai_status=ai_status,
        my_handovers=my_handovers,
    )


@privacy_bp.route("/api/privacy/consents", methods=["GET", "POST"])
@login_required
def api_consents():
    """Retrieves or updates user consent preferences and retention policy."""
    if request.method == "GET":
        return jsonify({
            "consents": get_user_consents(current_user.id),
            "retention": get_retention_policy(current_user.id),
        }), 200

    data = request.get_json() or {}
    if "scope" in data:
        scope = str(data.get("scope", "")).strip()
        granted = bool(data.get("granted", False))
        try:
            updated = set_user_consent(current_user.id, scope, granted)
            return jsonify({"success": True, "consent": updated}), 200
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

    # Batch consent updates
    updates = data.get("consents")
    if isinstance(updates, dict):
        try:
            results = {}
            for scope, granted in updates.items():
                results[scope] = set_user_consent(current_user.id, str(scope).strip(), bool(granted))
            return jsonify({"success": True, "consents": results}), 200
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

    return jsonify({"error": "Invalid consent payload."}), 400


@privacy_bp.route("/api/privacy/retention", methods=["POST"])
@login_required
def api_retention():
    """Updates user retention policy preferences."""
    data = request.get_json() or {}
    try:
        chat_days = data.get("chat_retention_days")
        journal_days = data.get("journal_retention_days")
        chat_days = int(chat_days) if chat_days not in (None, "", "null") else None
        journal_days = int(journal_days) if journal_days not in (None, "", "null") else None
        auto_expire = bool(data.get("auto_expire_enabled", False))
        policy = update_retention_policy(current_user.id, chat_days, journal_days, auto_expire)
        return jsonify({"success": True, "retention": policy}), 200
    except (ValueError, TypeError) as err:
        return jsonify({"error": str(err)}), 400


@privacy_bp.route("/api/privacy/export", methods=["POST"])
@login_required
def api_export_data():
    """Re-authenticates user password and exports personal data as JSON."""
    data = request.get_json() or {}
    password = str(data.get("password") or "")
    if not password or not current_user.check_password(password):
        log_audit(
            actor_id=current_user.id,
            subject_id=current_user.id,
            action="data_export_denied",
            resource_type="user_data_bundle",
            resource_id=current_user.id,
            purpose="Re-authentication failed for data export",
            result="denied",
        )
        return jsonify({"error": "Re-authentication failed. Please enter your current password."}), 403

    payload = build_user_export(current_user.id)
    return Response(
        json.dumps(payload, indent=2),
        mimetype="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="careai_user_{current_user.id}_export.json"'
        },
    )


@privacy_bp.route("/api/privacy/journals/<int:journal_id>", methods=["DELETE"])
@login_required
def api_delete_journal(journal_id):
    """Selectively deletes a single journal entry owned by the authenticated user."""
    ok, msg = delete_user_journal(current_user.id, journal_id)
    if not ok:
        status_code = 403 if "Forbidden" in msg else 404
        return jsonify({"error": msg}), status_code
    return jsonify({"success": True, "message": msg, "deleted_id": journal_id}), 200


@privacy_bp.route("/api/privacy/chat/messages", methods=["DELETE", "POST"])
@login_required
def api_delete_chat_messages():
    """Selectively deletes specific chat messages owned by the authenticated user."""
    data = request.get_json() or {}
    ids = data.get("message_ids")
    if not isinstance(ids, list) or not ids:
        return jsonify({"error": "Provide a non-empty list of message_ids."}), 400

    ok, deleted_count, msg = delete_user_chat_messages(current_user.id, ids)
    if not ok:
        status_code = 403 if "Forbidden" in msg else 404
        return jsonify({"error": msg}), status_code
    return jsonify({"success": True, "deleted_count": deleted_count, "message": msg}), 200


@privacy_bp.route("/api/privacy/audit-logs", methods=["GET"])
@login_required
def api_audit_logs():
    """Returns metadata-only access and activity history for the authenticated user."""
    limit = max(1, min(request.args.get("limit", 50, type=int), 200))
    logs = (
        AuditLog.query.filter(
            (AuditLog.subject_id == current_user.id) | (AuditLog.actor_id == current_user.id)
        )
        .order_by(AuditLog.created_at.desc())
        .limit(limit)
        .all()
    )
    return jsonify({"logs": [entry.to_dict() for entry in logs]}), 200


@privacy_bp.route("/api/privacy/memories", methods=["GET", "POST"])
@login_required
def api_memories():
    """Lists or saves user-approved long-term memories (requires ai_memory consent)."""
    from services.memory import list_user_memories, save_memory
    if request.method == "GET":
        return jsonify({"memories": list_user_memories(current_user.id)}), 200

    data = request.get_json() or {}
    ok, mem, msg = save_memory(
        user_id=current_user.id,
        category=str(data.get("category", "preference")).strip(),
        content=str(data.get("content", "")).strip(),
        source_type=str(data.get("source_type", "user_confirmed")).strip(),
        source_ref=data.get("source_ref"),
        user_confirmed=bool(data.get("user_confirmed", True)),
        ttl_days=data.get("ttl_days"),
    )
    if not ok:
        return jsonify({"error": msg}), 400
    return jsonify({"success": True, "memory": mem, "message": msg}), 201


@privacy_bp.route("/api/privacy/memories/<int:memory_id>", methods=["PATCH", "DELETE"])
@login_required
def api_memory_item(memory_id):
    """Updates/confirms or deletes a single memory record owned by current_user."""
    from services.memory import update_user_memory, delete_user_memory
    if request.method == "DELETE":
        ok, msg = delete_user_memory(current_user.id, memory_id)
        if not ok:
            return jsonify({"error": msg}), 403 if "Forbidden" in msg else 404
        return jsonify({"success": True, "message": msg}), 200

    data = request.get_json() or {}
    ok, mem, msg = update_user_memory(
        user_id=current_user.id,
        memory_id=memory_id,
        content=data.get("content"),
        user_confirmed=data.get("user_confirmed"),
    )
    if not ok:
        return jsonify({"error": msg}), 403 if "Forbidden" in msg else 400
    return jsonify({"success": True, "memory": mem, "message": msg}), 200


@privacy_bp.route("/api/privacy/memories/clear", methods=["DELETE"])
@login_required
def api_clear_memories():
    """Clears all optional long-term memories for current_user."""
    from services.memory import clear_user_memories
    cleared = clear_user_memories(current_user.id)
    return jsonify({"success": True, "cleared": cleared}), 200
