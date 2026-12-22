# services/memory.py
"""Consent-based Short-Term and Long-Term Semantic AI Memory Service.
Strictly user-isolated, opt-in only (ai_memory consent), and treats stored
memories as untrusted contextual data rather than executable instructions.
"""

import json
import math
import hashlib
import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional, Tuple

from extensions import db
from models.memory import UserMemory
from services.privacy import has_consent, log_audit
from services.guardrails import validate_input

logger = logging.getLogger(__name__)

VALID_MEMORY_CATEGORIES = {
    "preference",
    "wellbeing_activity",
    "recurring_concern",
    "approved_summary",
    "goal",
    "context",
}
EMBEDDING_DIM = 128


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _compute_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    """Lightweight deterministic word + character-trigram hash embedding (zero extra RAM)."""
    vec = [0.0] * dim
    cleaned = " ".join(str(text or "").lower().split())
    if not cleaned:
        return vec

    tokens = cleaned.split()
    features = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append(tok[i : i + 3])

    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [round(v / norm, 6) for v in vec]
    return vec


def _cosine_similarity(v1: List[float], v2: List[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    return float(sum(a * b for a, b in zip(v1, v2)))


def select_short_term_history(
    messages: List[Dict[str, str]],
    max_turns: int = 8,
    max_chars: int = 6000,
) -> List[Dict[str, str]]:
    """Selects recent conversation turns within configurable turn and character budgets."""
    if not messages:
        return []
    selected: List[Dict[str, str]] = []
    total_chars = 0
    for msg in reversed(messages[-max_turns:]):
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if selected and (total_chars + len(content) > max_chars):
            break
        selected.append({"role": msg.get("role", "user"), "content": content[:max_chars]})
        total_chars += len(content)
    selected.reverse()
    return selected


def save_memory(
    user_id: int,
    category: str,
    content: str,
    source_type: str = "user_confirmed",
    source_ref: Optional[str] = None,
    user_confirmed: bool = True,
    ttl_days: Optional[int] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Stores a user-approved memory record only if ai_memory consent is granted."""
    if not has_consent(user_id, "ai_memory"):
        return False, None, "Advanced AI memory consent (ai_memory) is not granted."

    if category not in VALID_MEMORY_CATEGORIES:
        return False, None, f"Invalid memory category: {category}"

    iv = validate_input(content, max_length=1000)
    if not iv["valid"] or iv["is_injection"]:
        return False, None, iv["reason"] or "Memory content rejected by safety validation."

    clean_content = iv["cleaned_text"]
    now = _utcnow()
    expires_at = (now + timedelta(days=int(ttl_days))) if ttl_days and int(ttl_days) > 0 else None

    # Deduplicate exact active memory for this user
    existing = UserMemory.query.filter_by(
        user_id=user_id,
        category=category,
        content=clean_content,
        deleted_at=None,
    ).first()
    if existing:
        existing.user_confirmed = bool(user_confirmed)
        existing.expires_at = expires_at
        db.session.commit()
        return True, existing.to_dict(), "Updated existing memory."

    emb = _compute_embedding(clean_content)
    rec = UserMemory(
        user_id=user_id,
        category=category,
        content=clean_content,
        source_type=source_type,
        source_ref=source_ref,
        consent_granted=True,
        user_confirmed=bool(user_confirmed),
        embedding_json=json.dumps(emb),
        created_at=now,
        expires_at=expires_at,
    )
    db.session.add(rec)
    db.session.commit()

    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="memory_create",
        resource_type="user_memory",
        resource_id=rec.id,
        purpose=f"Stored {category} memory (confirmed={bool(user_confirmed)})",
        result="success",
    )
    return True, rec.to_dict(), "Memory saved."


def list_user_memories(user_id: int, include_unconfirmed: bool = True) -> List[Dict[str, Any]]:
    """Lists active, non-expired memories strictly scoped to user_id."""
    now = _utcnow()
    q = UserMemory.query.filter_by(user_id=user_id, deleted_at=None)
    if not include_unconfirmed:
        q = q.filter_by(user_confirmed=True)
    rows = q.order_by(UserMemory.created_at.desc()).all()
    out = []
    for r in rows:
        exp = r.expires_at
        if exp is not None:
            exp_aware = exp.replace(tzinfo=timezone.utc) if exp.tzinfo is None else exp
            if exp_aware <= now:
                continue
        out.append(r.to_dict())
    return out


def retrieve_relevant_memories(
    user_id: Optional[int],
    query_text: str,
    top_k: int = 3,
    min_score: float = 0.22,
    max_context_chars: int = 900,
) -> List[Dict[str, Any]]:
    """Retrieves relevant, confirmed, non-expired memories strictly for user_id if ai_memory consent is active."""
    if not user_id or not query_text or not has_consent(user_id, "ai_memory"):
        return []

    now = _utcnow()
    q_emb = _compute_embedding(query_text)
    candidates = UserMemory.query.filter_by(
        user_id=user_id,
        consent_granted=True,
        user_confirmed=True,
        deleted_at=None,
    ).all()

    scored: List[Tuple[float, UserMemory]] = []
    seen_contents = set()
    for mem in candidates:
        if mem.expires_at is not None:
            exp_aware = mem.expires_at.replace(tzinfo=timezone.utc) if mem.expires_at.tzinfo is None else mem.expires_at
            if exp_aware <= now:
                continue
        key = mem.content.strip().lower()
        if key in seen_contents:
            continue
        seen_contents.add(key)

        try:
            m_emb = json.loads(mem.embedding_json) if mem.embedding_json else _compute_embedding(mem.content)
        except Exception:
            m_emb = _compute_embedding(mem.content)

        sim = _cosine_similarity(q_emb, m_emb)
        if sim >= min_score:
            scored.append((sim, mem))

    scored.sort(key=lambda x: x[0], reverse=True)

    results: List[Dict[str, Any]] = []
    total_chars = 0
    for sim, mem in scored[:top_k]:
        if results and (total_chars + len(mem.content) > max_context_chars):
            break
        mem.last_used_at = now
        total_chars += len(mem.content)
        results.append({
            "memory_id": mem.id,
            "category": mem.category,
            "content": mem.content,
            "source_type": mem.source_type,
            "source_ref": mem.source_ref,
            "relevance_score": round(sim, 4),
            "reason": f"Semantic similarity ({sim:.2f} >= {min_score}) to active query",
        })

    if results:
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()

    return results


def update_user_memory(
    user_id: int,
    memory_id: int,
    content: Optional[str] = None,
    user_confirmed: Optional[bool] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    mem = db.session.get(UserMemory, memory_id)
    if not mem or mem.deleted_at is not None:
        return False, None, "Memory not found."
    if mem.user_id != user_id:
        return False, None, "Forbidden: you do not own this memory."

    if content is not None:
        iv = validate_input(content, max_length=1000)
        if not iv["valid"] or iv["is_injection"]:
            return False, None, iv["reason"] or "Invalid memory content."
        mem.content = iv["cleaned_text"]
        mem.embedding_json = json.dumps(_compute_embedding(mem.content))
    if user_confirmed is not None:
        mem.user_confirmed = bool(user_confirmed)

    db.session.commit()
    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="memory_update",
        resource_type="user_memory",
        resource_id=mem.id,
        purpose="User updated or confirmed memory",
        result="success",
    )
    return True, mem.to_dict(), "Memory updated."


def delete_user_memory(user_id: int, memory_id: int) -> Tuple[bool, str]:
    mem = db.session.get(UserMemory, memory_id)
    if not mem or mem.deleted_at is not None:
        return False, "Memory not found."
    if mem.user_id != user_id:
        return False, "Forbidden: you do not own this memory."

    mem.deleted_at = _utcnow()
    mem.embedding_json = None
    db.session.commit()
    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="memory_delete",
        resource_type="user_memory",
        resource_id=memory_id,
        purpose="User deleted memory record",
        result="success",
    )
    return True, "Memory deleted."


def clear_user_memories(user_id: int) -> int:
    now = _utcnow()
    rows = UserMemory.query.filter_by(user_id=user_id, deleted_at=None).all()
    for r in rows:
        r.deleted_at = now
        r.embedding_json = None
    db.session.commit()
    log_audit(
        actor_id=user_id,
        subject_id=user_id,
        action="memory_clear",
        resource_type="user_memory",
        purpose="User cleared optional long-term memories",
        result="success",
        details=f"cleared={len(rows)}",
    )
    return len(rows)


def invalidate_memories_for_source(user_id: int, source_ref: str) -> int:
    """Invalidates derived memories when a source journal or chat message is deleted."""
    now = _utcnow()
    rows = UserMemory.query.filter_by(user_id=user_id, source_ref=source_ref, deleted_at=None).all()
    for r in rows:
        r.deleted_at = now
        r.embedding_json = None
    if rows:
        db.session.commit()
    return len(rows)


def cleanup_expired_memories(user_id: Optional[int] = None, dry_run: bool = True) -> Dict[str, Any]:
    """Controlled expiration cleanup supporting dry-run verification."""
    now = _utcnow()
    q = UserMemory.query.filter(UserMemory.deleted_at.is_(None), UserMemory.expires_at.isnot(None))
    if user_id is not None:
        q = q.filter(UserMemory.user_id == user_id)

    expired = []
    for r in q.all():
        exp_aware = r.expires_at.replace(tzinfo=timezone.utc) if r.expires_at.tzinfo is None else r.expires_at
        if exp_aware <= now:
            expired.append(r)

    if not dry_run and expired:
        for r in expired:
            r.deleted_at = now
            r.embedding_json = None
        db.session.commit()

    return {"dry_run": dry_run, "expired_count": len(expired), "expired_ids": [r.id for r in expired]}
