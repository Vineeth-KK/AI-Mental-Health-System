# services/privacy.py
"""Privacy, consent enforcement, data export, selective deletion, and audit logging service."""

import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple

from extensions import db
from models.user import User
from models.checkin import CheckIn
from models.journal import JournalEntry
from models.chat import ChatMessage
from models.case_note import CaseSummary
from models.privacy import (
    UserConsent,
    ConsentHistory,
    AuditLog,
    RetentionPolicy,
    CounselorAccessScope,
)

logger = logging.getLogger(__name__)

CONSENT_VERSION = "1.0"

CONSENT_CATALOG: List[Dict[str, Any]] = [
    {
        "scope": "journal_analysis",
        "label": "Historical Journal Analysis",
        "purpose": "Allow multi-entry longitudinal analysis across past journal reflections.",
        "available_now": True,
        "essential": False,
        "default_granted": False,
    },
    {
        "scope": "chat_analysis",
        "label": "Historical Conversation Analysis",
        "purpose": "Allow conversational distress signals to be included in longitudinal summaries.",
        "available_now": True,
        "essential": False,
        "default_granted": False,
    },
    {
        "scope": "wellbeing_analytics",
        "label": "Personalised Wellbeing Analytics",
        "purpose": "Allow extended trend aggregation and personalised insight generation.",
        "available_now": True,
        "essential": False,
        "default_granted": False,
    },
    {
        "scope": "counselor_access",
        "label": "Routine Counselor Access to Personal Information",
        "purpose": "Allow authorized human counselors to review your check-ins, journals, and case summaries.",
        "available_now": True,
        "essential": False,
        "default_granted": False,
    },
    {
        "scope": "ai_memory",
        "label": "Advanced Long-Term AI Memory",
        "purpose": "Opt-in user-approved preferences, goals, and summaries retrieved across sessions.",
        "available_now": True,
        "essential": False,
        "default_granted": False,
    },
    {
        "scope": "voice_processing",
        "label": "Voice Companion Microphone & Transcription",
        "purpose": "Allow explicit user-initiated voice input and speech-to-text transcription (no background listening).",
        "available_now": True,
        "essential": False,
        "default_granted": False,
    },
    {
        "scope": "external_speech_disclosure",
        "label": "Browser / External Speech API Processing",
        "purpose": "Acknowledge that browser Web Speech APIs may transmit audio/text to browser-vendor speech servers.",
        "available_now": True,
        "essential": False,
        "default_granted": False,
    },
    {
        "scope": "voice_audio_retention",
        "label": "Optional Raw Audio Retention (Disabled)",
        "purpose": "Raw audio retention remains disabled by default; only ephemeral processing and text transcripts are used.",
        "available_now": False,
        "essential": False,
        "default_granted": False,
    },
]

VALID_SCOPES = {item["scope"]: item for item in CONSENT_CATALOG}


def _utcnow():
    return datetime.now(timezone.utc)


def log_audit(
    actor_id: Optional[int],
    subject_id: Optional[int],
    action: str,
    resource_type: str,
    resource_id: Optional[int] = None,
    purpose: str = "",
    result: str = "success",
    details: str = "",
) -> None:
    """Append metadata-only audit event. Never stores raw journals, chats, or credentials."""
    try:
        entry = AuditLog(
            actor_id=actor_id,
            subject_id=subject_id,
            action=str(action)[:64],
            resource_type=str(resource_type)[:64],
            resource_id=resource_id,
            purpose=str(purpose)[:255] if purpose else None,
            result=str(result)[:32],
            details=str(details)[:255] if details else None,
        )
        db.session.add(entry)
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        logger.warning(f"Audit log write skipped: {exc}")


def get_user_consents(user_id: int) -> List[Dict[str, Any]]:
    """Returns all cataloged consent preferences for user_id, defaulting optional scopes to False."""
    existing = {
        c.scope: c
        for c in UserConsent.query.filter_by(user_id=user_id).all()
    }
    output = []
    for meta in CONSENT_CATALOG:
        scope = meta["scope"]
        rec = existing.get(scope)
        output.append({
            "scope": scope,
            "label": meta["label"],
            "purpose": meta["purpose"],
            "available_now": meta["available_now"],
            "essential": meta["essential"],
            "granted": bool(rec.granted) if rec else bool(meta["default_granted"]),
            "version": rec.version if rec else CONSENT_VERSION,
            "updated_at": rec.updated_at.isoformat() if rec and rec.updated_at else None,
            "withdrawn_at": rec.withdrawn_at.isoformat() if rec and rec.withdrawn_at else None,
        })
    return output


def has_consent(user_id: Optional[int], scope: str) -> bool:
    """Backend enforcement helper: returns True only if user explicitly granted the scope."""
    if not user_id or scope not in VALID_SCOPES:
        return False
    rec = UserConsent.query.filter_by(user_id=user_id, scope=scope).first()
    return bool(rec and rec.granted)


def set_user_consent(user_id: int, scope: str, granted: bool) -> Dict[str, Any]:
    """Grants or withdraws a consent scope, records ConsentHistory, and writes AuditLog."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"Unsupported consent scope: {scope}")

    meta = VALID_SCOPES[scope]
    if granted and not meta["available_now"]:
        raise ValueError(f"Consent scope '{scope}' is for a future feature that is currently unavailable.")

    now = _utcnow()
    rec = UserConsent.query.filter_by(user_id=user_id, scope=scope).first()
    if not rec:
        rec = UserConsent(
            user_id=user_id,
            scope=scope,
            granted=bool(granted),
            purpose=meta["purpose"],
            version=CONSENT_VERSION,
            updated_at=now,
            withdrawn_at=None if granted else now,
        )
        db.session.add(rec)
    else:
        rec.granted = bool(granted)
        rec.purpose = meta["purpose"]
        rec.version = CONSENT_VERSION
        rec.updated_at = now
        rec.withdrawn_at = None if granted else now

    action_str = "granted" if granted else "withdrawn"
    db.session.add(ConsentHistory(
        user_id=user_id,
        scope=scope,
        action=action_str,
        purpose=meta["purpose"],
        version=CONSENT_VERSION,
        recorded_at=now,
    ))
    db.session.commit()

    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="consent_update",
        resource_type="user_consent",
        resource_id=rec.id,
        purpose=f"{scope}:{action_str}",
        result="success",
        details=f"scope={scope}, status={action_str}, version={CONSENT_VERSION}",
    )
    if not granted and scope in ("wellbeing_analytics", "journal_analysis", "chat_analysis", "ai_memory"):
        try:
            from services.intelligence import invalidate_user_insights
            invalidate_user_insights(user_id)
        except Exception:
            pass
        try:
            from services.planning import invalidate_user_plans
            invalidate_user_plans(user_id)
        except Exception:
            pass
    return rec.to_dict()


def set_counselor_scope(patient_id: int, counselor_id: Optional[int]) -> None:
    """Optionally restricts counselor access to a specific counselor_id, or clears restriction if None."""
    active_scopes = CounselorAccessScope.query.filter_by(patient_id=patient_id, is_active=True).all()
    now = _utcnow()
    for sc in active_scopes:
        sc.is_active = False
        sc.revoked_at = now
    if counselor_id is not None:
        db.session.add(CounselorAccessScope(
            patient_id=patient_id,
            counselor_id=counselor_id,
            is_active=True,
            created_at=now,
        ))
    db.session.commit()


def can_counselor_access_patient(counselor_id: Optional[int], patient_id: Optional[int]) -> bool:
    """Returns True only if patient granted routine counselor_access consent and scope permits counselor_id."""
    if not counselor_id or not patient_id:
        return False
    if not has_consent(patient_id, "counselor_access"):
        return False
    active_scopes = CounselorAccessScope.query.filter_by(patient_id=patient_id, is_active=True).all()
    if not active_scopes:
        return True
    return any(sc.counselor_id == counselor_id for sc in active_scopes)


def get_retention_policy(user_id: int) -> Dict[str, Any]:
    rec = RetentionPolicy.query.filter_by(user_id=user_id).first()
    if not rec:
        return {
            "chat_retention_days": None,
            "journal_retention_days": None,
            "auto_expire_enabled": False,
            "updated_at": None,
        }
    return rec.to_dict()


def update_retention_policy(
    user_id: int,
    chat_retention_days: Optional[int],
    journal_retention_days: Optional[int],
    auto_expire_enabled: bool,
) -> Dict[str, Any]:
    for val in (chat_retention_days, journal_retention_days):
        if val is not None and (val < 1 or val > 3650):
            raise ValueError("Retention days must be between 1 and 3650.")

    rec = RetentionPolicy.query.filter_by(user_id=user_id).first()
    if not rec:
        rec = RetentionPolicy(user_id=user_id)
        db.session.add(rec)
    rec.chat_retention_days = chat_retention_days
    rec.journal_retention_days = journal_retention_days
    rec.auto_expire_enabled = bool(auto_expire_enabled)
    rec.updated_at = _utcnow()
    db.session.commit()

    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="retention_update",
        resource_type="retention_policy",
        resource_id=rec.id,
        purpose="User updated retention preferences",
        result="success",
        details=f"auto_expire={bool(auto_expire_enabled)}",
    )
    return rec.to_dict()


def build_user_export(user_id: int) -> Dict[str, Any]:
    """Exports all user-owned records in JSON-serializable form, excluding credentials and internal secrets."""
    user = db.session.get(User, user_id)
    if not user:
        raise ValueError("User not found")

    checkins = [
        {
            "id": c.id,
            "mood": c.mood,
            "anxiety": c.anxiety,
            "stress": c.stress,
            "sleep_quality": c.sleep_quality,
            "isolation_score": c.isolation_score,
            "distress_score": c.distress_score,
            "distress_level": c.distress_level,
            "timestamp": c.timestamp.isoformat() if c.timestamp else None,
        }
        for c in CheckIn.query.filter_by(user_id=user_id).order_by(CheckIn.timestamp.asc()).all()
    ]

    journals = [
        {
            "id": j.id,
            "content": j.content,
            "created_at": j.created_at.isoformat() if j.created_at else None,
        }
        for j in JournalEntry.query.filter_by(user_id=user_id).order_by(JournalEntry.created_at.asc()).all()
    ]

    chat_messages = [
        m.to_dict()
        for m in ChatMessage.query.filter_by(user_id=user_id).order_by(ChatMessage.timestamp.asc()).all()
    ]

    consent_history = [
        h.to_dict()
        for h in ConsentHistory.query.filter_by(user_id=user_id).order_by(ConsentHistory.recorded_at.desc()).all()
    ]

    access_history = [
        a.to_dict()
        for a in AuditLog.query.filter(
            (AuditLog.subject_id == user_id) | (AuditLog.actor_id == user_id)
        ).order_by(AuditLog.created_at.desc()).limit(200).all()
    ]

    from models.voice import VoicePreference
    from models.planning import WellbeingPlan
    from models.intelligence import ConfirmedTheme
    vp = VoicePreference.query.filter_by(user_id=user_id).first()
    plans = [p.to_dict() for p in WellbeingPlan.query.filter_by(user_id=user_id).order_by(WellbeingPlan.created_at.desc()).all()]
    themes = [t.to_dict() for t in ConfirmedTheme.query.filter_by(user_id=user_id).all()]

    export_payload = {
        "exported_at": _utcnow().isoformat(),
        "application": "CareAI (Non-Diagnostic Wellbeing Support)",
        "profile": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "role": user.role,
            "registered_on": user.registered_on.isoformat() if user.registered_on else None,
        },
        "checkins": checkins,
        "journals": journals,
        "chat_messages": chat_messages,
        "confirmed_themes": themes,
        "wellbeing_plans": plans,
        "voice_preferences": vp.to_dict() if vp else None,
        "consents": get_user_consents(user_id),
        "consent_history": consent_history,
        "retention_policy": get_retention_policy(user_id),
        "access_history": access_history,
    }

    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="data_export",
        resource_type="user_data_bundle",
        resource_id=user_id,
        purpose="User personal data JSON export",
        result="success",
        details=f"checkins={len(checkins)}, journals={len(journals)}, chats={len(chat_messages)}",
    )
    return export_payload


def _mark_derived_draft_summaries_stale(user_id: int, source_label: str) -> int:
    """Updates unapproved draft/awaiting_review CaseSummary records when source data is deleted; preserves SafetyAlerts."""
    drafts = CaseSummary.query.filter(
        CaseSummary.user_id == user_id,
        CaseSummary.status.in_(["draft", "awaiting_review"]),
    ).all()
    for d in drafts:
        d.status = "source_deleted"
        d.full_content = (
            f"[Derived draft invalidated: user deleted {source_label} records on "
            f"{_utcnow().strftime('%Y-%m-%d %H:%M UTC')}. Regenerate with current consented records.]"
        )
    return len(drafts)


def delete_user_journal(user_id: int, journal_id: int) -> Tuple[bool, str]:
    """Deletes a single journal entry owned by user_id and handles derived draft summaries."""
    entry = db.session.get(JournalEntry, journal_id)
    if not entry:
        return False, "Journal entry not found."
    if entry.user_id != user_id:
        log_audit(
            actor_id=user_id,
            subject_id=entry.user_id,
            action="journal_delete_denied",
            resource_type="journal",
            resource_id=journal_id,
            purpose="Unauthorized journal deletion attempt",
            result="denied",
            details="Ownership mismatch",
        )
        return False, "Forbidden: you do not own this journal entry."

    db.session.delete(entry)
    stale_count = _mark_derived_draft_summaries_stale(user_id, "journal")
    from services.memory import invalidate_memories_for_source
    mem_removed = invalidate_memories_for_source(user_id, f"journal:{journal_id}")
    try:
        from services.intelligence import invalidate_user_insights
        invalidate_user_insights(user_id)
    except Exception:
        pass
    try:
        from services.planning import invalidate_user_plans
        invalidate_user_plans(user_id)
    except Exception:
        pass
    db.session.commit()

    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="journal_delete",
        resource_type="journal",
        resource_id=journal_id,
        purpose="User selective journal deletion",
        result="success",
        details=f"derived_drafts_invalidated={stale_count}, derived_memories_removed={mem_removed}",
    )
    return True, "Journal entry deleted."


def delete_user_chat_messages(user_id: int, message_ids: List[int]) -> Tuple[bool, int, str]:
    """Selectively deletes chat messages owned by user_id without touching other users or SafetyAlerts."""
    clean_ids = []
    for mid in message_ids:
        try:
            clean_ids.append(int(mid))
        except (TypeError, ValueError):
            continue
    if not clean_ids:
        return False, 0, "No valid message IDs provided."

    msgs = ChatMessage.query.filter(ChatMessage.id.in_(clean_ids)).all()
    if not msgs:
        return False, 0, "No matching messages found."

    unauthorized = [m for m in msgs if m.user_id != user_id]
    if unauthorized:
        log_audit(
            actor_id=user_id,
            subject_id=unauthorized[0].user_id,
            action="chat_delete_denied",
            resource_type="chat_message",
            resource_id=unauthorized[0].id,
            purpose="Unauthorized chat message deletion attempt",
            result="denied",
            details="Ownership mismatch",
        )
        return False, 0, "Forbidden: cannot delete another user's messages."

    deleted_count = len(msgs)
    from services.memory import invalidate_memories_for_source
    mem_removed = 0
    for m in msgs:
        mem_removed += invalidate_memories_for_source(user_id, f"chat:{m.id}")
        db.session.delete(m)
    stale_count = _mark_derived_draft_summaries_stale(user_id, "chat")
    try:
        from services.intelligence import invalidate_user_insights
        invalidate_user_insights(user_id)
    except Exception:
        pass
    try:
        from services.planning import invalidate_user_plans
        invalidate_user_plans(user_id)
    except Exception:
        pass
    db.session.commit()

    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="chat_delete",
        resource_type="chat_message",
        resource_id=None,
        purpose="User selective chat deletion",
        result="success",
        details=f"deleted={deleted_count}, derived_drafts_invalidated={stale_count}, derived_memories_removed={mem_removed}",
    )
    return True, deleted_count, f"Deleted {deleted_count} message(s)."
