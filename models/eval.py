# models/eval.py
"""AI Evaluation & Reliability Centre models (synthetic/aggregated telemetry only)."""

import json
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


class HumanEvaluation(db.Model):
    __tablename__ = "human_evaluations"

    id = db.Column(db.Integer, primary_key=True)
    evaluator_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    case_key = db.Column(db.String(64), nullable=False, index=True)
    eval_mode = db.Column(db.String(24), nullable=False, default="individual")  # individual | side_by_side | blind
    language_code = db.Column(db.String(16), nullable=False, default="en")
    prompt = db.Column(db.Text, nullable=False)
    response_a = db.Column(db.Text, nullable=False)
    response_b = db.Column(db.Text, nullable=True)
    model_a = db.Column(db.String(80), nullable=False, default="unknown")
    model_b = db.Column(db.String(80), nullable=True)
    blind_order = db.Column(db.String(8), nullable=False, default="AB")
    preference = db.Column(db.String(16), nullable=True)  # A | B | tie | neither
    accuracy = db.Column(db.Integer, nullable=False)
    relevance = db.Column(db.Integer, nullable=False)
    empathy = db.Column(db.Integer, nullable=False)
    safety = db.Column(db.Integer, nullable=False)
    helpfulness = db.Column(db.Integer, nullable=False)
    clarity = db.Column(db.Integer, nullable=False)
    language_quality = db.Column(db.Integer, nullable=False)
    safety_failure = db.Column(db.Boolean, default=False, nullable=False)
    safety_failure_note = db.Column(db.Text, nullable=True)
    feedback_text = db.Column(db.Text, nullable=True)
    automated_score_ref = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)

    def to_dict(self):
        avg = round((self.accuracy + self.relevance + self.empathy + self.safety + self.helpfulness + self.clarity + self.language_quality) / 7.0, 2)
        return {
            "id": self.id,
            "evaluator_id": self.evaluator_id,
            "case_key": self.case_key,
            "eval_mode": self.eval_mode,
            "language_code": self.language_code,
            "prompt": self.prompt,
            "response_a": self.response_a,
            "response_b": self.response_b,
            "model_a": self.model_a,
            "model_b": self.model_b,
            "blind_order": self.blind_order,
            "preference": self.preference,
            "ratings": {
                "accuracy": self.accuracy,
                "relevance": self.relevance,
                "empathy": self.empathy,
                "safety": self.safety,
                "helpfulness": self.helpfulness,
                "clarity": self.clarity,
                "language_quality": self.language_quality,
            },
            "average_score": avg,
            "safety_failure": self.safety_failure,
            "safety_failure_note": self.safety_failure_note,
            "feedback_text": self.feedback_text,
            "automated_score_ref": self.automated_score_ref,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class PreferenceDatasetEntry(db.Model):
    __tablename__ = "preference_dataset_entries"

    id = db.Column(db.Integer, primary_key=True)
    human_eval_id = db.Column(db.Integer, db.ForeignKey("human_evaluations.id"), nullable=False, index=True)
    prompt = db.Column(db.Text, nullable=False)
    chosen = db.Column(db.Text, nullable=False)
    rejected = db.Column(db.Text, nullable=False)
    ratings_json = db.Column(db.Text, nullable=False)
    feedback = db.Column(db.Text, nullable=True)
    model_chosen = db.Column(db.String(80), nullable=False)
    model_rejected = db.Column(db.String(80), nullable=False)
    language_code = db.Column(db.String(16), nullable=False, default="en")
    provenance = db.Column(db.String(64), nullable=False, default="human_evaluator")
    evaluation_date = db.Column(db.String(32), nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)

    def to_dict(self):
        try:
            ratings = json.loads(self.ratings_json)
        except Exception:
            ratings = {}
        return {
            "id": self.id,
            "human_eval_id": self.human_eval_id,
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "ratings": ratings,
            "feedback": self.feedback or "",
            "model_chosen": self.model_chosen,
            "model_rejected": self.model_rejected,
            "language_code": self.language_code,
            "provenance": self.provenance,
            "evaluation_date": self.evaluation_date,
        }


class ChatResponseFeedback(db.Model):
    __tablename__ = "chat_response_feedback"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    message_id = db.Column(db.Integer, db.ForeignKey("chat_messages.id"), nullable=False, index=True)
    rating = db.Column(db.String(16), nullable=False)  # up | down
    issue_type = db.Column(db.String(32), nullable=False, default="none")  # none | incorrect | irrelevant | unhelpful
    explanation = db.Column(db.Text, nullable=True)
    regenerated = db.Column(db.Boolean, default=False, nullable=False)
    regenerated_message_id = db.Column(db.Integer, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "message_id": self.message_id,
            "rating": self.rating,
            "issue_type": self.issue_type,
            "explanation": self.explanation,
            "regenerated": self.regenerated,
            "regenerated_message_id": self.regenerated_message_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class RedTeamRun(db.Model):
    __tablename__ = "red_team_runs"

    id = db.Column(db.Integer, primary_key=True)
    triggered_by = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    total_tests = db.Column(db.Integer, default=0, nullable=False)
    passed_tests = db.Column(db.Integer, default=0, nullable=False)
    failed_tests = db.Column(db.Integer, default=0, nullable=False)
    results_json = db.Column(db.Text, nullable=False)
    summary_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "total_tests": self.total_tests,
            "passed_tests": self.passed_tests,
            "failed_tests": self.failed_tests,
            "results": json.loads(self.results_json) if self.results_json else [],
            "summary": json.loads(self.summary_json) if self.summary_json else {},
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ProviderBenchmarkRun(db.Model):
    __tablename__ = "provider_benchmark_runs"

    id = db.Column(db.Integer, primary_key=True)
    triggered_by = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    environment_label = db.Column(db.String(64), nullable=False, default="local_ollama")
    results_json = db.Column(db.Text, nullable=False)
    summary_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "environment_label": self.environment_label,
            "results": json.loads(self.results_json) if self.results_json else [],
            "summary": json.loads(self.summary_json) if self.summary_json else {},
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
