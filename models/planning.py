# models/planning.py
"""Database models for Phase 5: Adaptive Wellbeing Action Plans & Human-in-the-Loop Counselor Reviews."""

import json
from datetime import datetime, timezone
from extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


class WellbeingPlan(db.Model):
    __tablename__ = "wellbeing_plans"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    goal = db.Column(db.String(255), nullable=False)
    period = db.Column(db.String(16), nullable=False, default="daily")  # daily | weekly
    status = db.Column(db.String(24), nullable=False, default="active")  # active | paused | discontinued | archived
    version = db.Column(db.Integer, nullable=False, default=1)
    preferences_json = db.Column(db.Text, nullable=True)
    explanation_json = db.Column(db.Text, nullable=True)
    adaptation_reason = db.Column(db.Text, nullable=True)
    invalidated_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)

    activities = db.relationship("PlanActivity", backref="plan", lazy=True, cascade="all, delete-orphan")
    revisions = db.relationship("PlanRevision", backref="plan", lazy=True, cascade="all, delete-orphan")

    def to_dict(self):
        try:
            prefs = json.loads(self.preferences_json) if self.preferences_json else {}
        except Exception:
            prefs = {}
        try:
            expl = json.loads(self.explanation_json) if self.explanation_json else {}
        except Exception:
            expl = {}
        acts = [a.to_dict() for a in self.activities]
        completed = sum(1 for a in acts if a["status"] == "completed")
        total = len(acts)
        return {
            "id": self.id,
            "user_id": self.user_id,
            "goal": self.goal,
            "period": self.period,
            "status": self.status,
            "version": self.version,
            "preferences": prefs,
            "explanation": expl,
            "adaptation_reason": self.adaptation_reason,
            "invalidated_at": self.invalidated_at.isoformat() if self.invalidated_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "activities": acts,
            "progress_pct": round((completed / total) * 100) if total else 0,
            "completed_count": completed,
            "total_count": total,
            "revisions": [r.to_dict() for r in sorted(self.revisions, key=lambda x: x.version, reverse=True)],
        }


class PlanActivity(db.Model):
    __tablename__ = "plan_activities"
    id = db.Column(db.Integer, primary_key=True)
    plan_id = db.Column(db.Integer, db.ForeignKey("wellbeing_plans.id"), nullable=False, index=True)
    catalog_id = db.Column(db.String(64), nullable=False)
    title = db.Column(db.String(160), nullable=False)
    category = db.Column(db.String(64), nullable=False)
    description = db.Column(db.Text, nullable=False)
    duration_minutes = db.Column(db.Integer, nullable=False, default=5)
    scheduled_slot = db.Column(db.String(32), nullable=False, default="Today")
    status = db.Column(db.String(24), nullable=False, default="pending")  # pending | completed | skipped | rejected
    evidence_ref = db.Column(db.String(160), nullable=True)
    completed_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)

    feedback_items = db.relationship("ActivityFeedback", backref="activity", lazy=True, cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "plan_id": self.plan_id,
            "catalog_id": self.catalog_id,
            "title": self.title,
            "category": self.category,
            "description": self.description,
            "duration_minutes": self.duration_minutes,
            "scheduled_slot": self.scheduled_slot,
            "status": self.status,
            "evidence_ref": self.evidence_ref,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "feedback": [f.to_dict() for f in self.feedback_items],
        }


class ActivityFeedback(db.Model):
    __tablename__ = "activity_feedback"
    id = db.Column(db.Integer, primary_key=True)
    activity_id = db.Column(db.Integer, db.ForeignKey("plan_activities.id"), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    feedback_type = db.Column(db.String(32), nullable=False)  # completed | skipped | helpful | not_helpful | too_difficult | not_suitable | prefer_different
    reason_code = db.Column(db.String(48), nullable=True)     # limited_time | low_energy | prefer_journaling | other
    notes = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "activity_id": self.activity_id,
            "user_id": self.user_id,
            "feedback_type": self.feedback_type,
            "reason_code": self.reason_code,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class PlanRevision(db.Model):
    __tablename__ = "plan_revisions"
    id = db.Column(db.Integer, primary_key=True)
    plan_id = db.Column(db.Integer, db.ForeignKey("wellbeing_plans.id"), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    version = db.Column(db.Integer, nullable=False)
    change_summary = db.Column(db.Text, nullable=False)
    adaptation_reason = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "plan_id": self.plan_id,
            "version": self.version,
            "change_summary": self.change_summary,
            "adaptation_reason": self.adaptation_reason,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class CounselorReview(db.Model):
    __tablename__ = "counselor_reviews"
    id = db.Column(db.Integer, primary_key=True)
    case_summary_id = db.Column(db.Integer, db.ForeignKey("case_summaries.id"), nullable=True, index=True)
    alert_id = db.Column(db.Integer, db.ForeignKey("alerts.id"), nullable=True, index=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    counselor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    review_status = db.Column(db.String(32), nullable=False, default="awaiting_review")  # ai_draft | awaiting_review | reviewed | corrected | approved | rejected
    counselor_notes = db.Column(db.Text, nullable=True)
    ai_feedback = db.Column(db.String(48), nullable=True)  # accurate | needs_correction | unsupported
    original_snapshot = db.Column(db.Text, nullable=True)
    revised_snapshot = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "case_summary_id": self.case_summary_id,
            "alert_id": self.alert_id,
            "patient_id": self.patient_id,
            "counselor_id": self.counselor_id,
            "review_status": self.review_status,
            "counselor_notes": self.counselor_notes,
            "ai_feedback": self.ai_feedback,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
