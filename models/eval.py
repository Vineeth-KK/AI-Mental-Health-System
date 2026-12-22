# models/eval.py
"""AI Evaluation & Reliability Centre models (synthetic/aggregated telemetry only)."""

from datetime import datetime, timezone
from extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


class RetrievalMetric(db.Model):
    __tablename__ = "retrieval_metrics"

    id = db.Column(db.Integer, primary_key=True)
    request_id = db.Column(db.String(64), nullable=True, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    method = db.Column(db.String(32), nullable=False)  # keyword, semantic, hybrid, hybrid_reranked
    results_count = db.Column(db.Integer, default=0, nullable=False)
    top_score = db.Column(db.Float, nullable=True)
    latency_ms = db.Column(db.Float, default=0.0, nullable=False)
    sources_json = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)


class EvalRun(db.Model):
    __tablename__ = "eval_runs"

    id = db.Column(db.Integer, primary_key=True)
    run_type = db.Column(db.String(32), nullable=False)  # rag, llm, safety, full
    triggered_by = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    total_cases = db.Column(db.Integer, default=0, nullable=False)
    passed_cases = db.Column(db.Integer, default=0, nullable=False)
    metrics_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)
