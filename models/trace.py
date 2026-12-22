# models/trace.py
"""Execution trace and LLM observability models (metadata-only, no raw private content)."""

from datetime import datetime, timezone
from extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


class AgentTrace(db.Model):
    __tablename__ = "agent_traces"

    id = db.Column(db.Integer, primary_key=True)
    request_id = db.Column(db.String(64), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    agent_name = db.Column(db.String(64), nullable=False)
    execution_order = db.Column(db.Integer, default=0, nullable=False)
    status = db.Column(db.String(32), nullable=False)  # completed, failed, skipped, not_required
    duration_ms = db.Column(db.Float, default=0.0, nullable=False)
    routing_decision = db.Column(db.String(128), nullable=True)
    retry_count = db.Column(db.Integer, default=0, nullable=False)
    provider = db.Column(db.String(32), nullable=True)
    model = db.Column(db.String(128), nullable=True)
    is_fallback = db.Column(db.Boolean, default=False, nullable=False)
    tokens_total = db.Column(db.Integer, nullable=True)
    validation_status = db.Column(db.String(32), default="valid", nullable=False)
    summary = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)

    user = db.relationship("User", backref=db.backref("agent_traces", lazy=True, cascade="all, delete-orphan"))

    def to_dict(self):
        return {
            "id": self.id,
            "request_id": self.request_id,
            "user_id": self.user_id,
            "agent_name": self.agent_name,
            "execution_order": self.execution_order,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 2),
            "routing_decision": self.routing_decision,
            "retry_count": self.retry_count,
            "provider": self.provider,
            "model": self.model,
            "is_fallback": bool(self.is_fallback),
            "tokens_total": self.tokens_total,
            "validation_status": self.validation_status,
            "summary": self.summary,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class LlmMetric(db.Model):
    __tablename__ = "llm_metrics"

    id = db.Column(db.Integer, primary_key=True)
    request_id = db.Column(db.String(64), nullable=True, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    task_type = db.Column(db.String(32), nullable=False)
    provider = db.Column(db.String(32), nullable=False)
    model = db.Column(db.String(128), nullable=False)
    latency_ms = db.Column(db.Float, default=0.0, nullable=False)
    retry_count = db.Column(db.Integer, default=0, nullable=False)
    status_code = db.Column(db.Integer, nullable=True)
    is_fallback = db.Column(db.Boolean, default=False, nullable=False)
    circuit_breaker_triggered = db.Column(db.Boolean, default=False, nullable=False)
    prompt_tokens = db.Column(db.Integer, nullable=True)
    completion_tokens = db.Column(db.Integer, nullable=True)
    total_tokens = db.Column(db.Integer, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)
