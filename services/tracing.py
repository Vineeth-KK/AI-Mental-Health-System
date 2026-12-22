# services/tracing.py
"""Runtime execution tracing and LLM metric persistence (metadata-only, user-scoped)."""

import logging
from typing import List, Dict, Any, Optional
from flask import has_app_context
from extensions import db
from models.trace import AgentTrace, LlmMetric

logger = logging.getLogger(__name__)


def record_execution_traces(request_id: str, user_id: Optional[int], trace_entries: List[Dict[str, Any]]) -> int:
    """Persists sanitized execution trace metadata for completed/failed/skipped agents."""
    if not has_app_context() or not user_id or not trace_entries:
        return 0
    count = 0
    try:
        for idx, item in enumerate(trace_entries, start=1):
            row = AgentTrace(
                request_id=str(request_id)[:64],
                user_id=int(user_id),
                agent_name=str(item.get("agent_name", "unknown"))[:64],
                execution_order=int(item.get("execution_order", idx)),
                status=str(item.get("status", "completed"))[:32],
                duration_ms=float(item.get("duration_ms", 0.0)),
                routing_decision=str(item.get("routing_decision", ""))[:128] or None,
                retry_count=int(item.get("retry_count", 0)),
                provider=str(item.get("provider", ""))[:32] or None,
                model=str(item.get("model", ""))[:128] or None,
                is_fallback=bool(item.get("is_fallback", False)),
                tokens_total=item.get("tokens_total"),
                validation_status=str(item.get("validation_status", "valid"))[:32],
                summary=str(item.get("summary", ""))[:255] or None,
            )
            db.session.add(row)
            count += 1
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        logger.warning(f"Trace persistence skipped: {exc}")
        return 0
    return count


def record_llm_metric(
    request_id: Optional[str],
    user_id: Optional[int],
    task_type: str,
    provider: str,
    model: str,
    latency_ms: float,
    retry_count: int = 0,
    status_code: Optional[int] = None,
    is_fallback: bool = False,
    circuit_breaker_triggered: bool = False,
    token_usage: Optional[Dict[str, Any]] = None,
) -> None:
    """Persists LLM call telemetry without storing prompt or response text."""
    if not has_app_context():
        return
    usage = token_usage or {}
    try:
        db.session.add(LlmMetric(
            request_id=str(request_id)[:64] if request_id else None,
            user_id=int(user_id) if user_id else None,
            task_type=str(task_type)[:32],
            provider=str(provider)[:32],
            model=str(model)[:128],
            latency_ms=float(latency_ms),
            retry_count=int(retry_count),
            status_code=status_code,
            is_fallback=bool(is_fallback),
            circuit_breaker_triggered=bool(circuit_breaker_triggered),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
        ))
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        logger.warning(f"LLM metric persistence skipped: {exc}")


def get_user_traces(user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves execution traces strictly scoped to user_id."""
    if not has_app_context() or not user_id:
        return []
    rows = (
        AgentTrace.query.filter_by(user_id=user_id)
        .order_by(AgentTrace.created_at.desc(), AgentTrace.execution_order.asc())
        .limit(max(1, min(limit, 200)))
        .all()
    )
    return [r.to_dict() for r in rows]
