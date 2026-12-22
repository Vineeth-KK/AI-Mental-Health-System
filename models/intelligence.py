# models/intelligence.py
"""Phase 4 models: Confirmed emotional themes and explainable wellbeing insights."""

from datetime import datetime, timezone
from extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


class ConfirmedTheme(db.Model):
    __tablename__ = "confirmed_themes"
    __table_args__ = (
        db.UniqueConstraint("user_id", "theme_key", name="uq_user_theme_key"),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    theme_key = db.Column(db.String(64), nullable=False)
    theme_label = db.Column(db.String(128), nullable=False)
    status = db.Column(db.String(32), default="proposed", nullable=False)  # proposed, confirmed, rejected, edited
    source_type = db.Column(db.String(32), default="journal", nullable=False)  # journal, chat, multi_source
    occurrence_count = db.Column(db.Integer, default=1, nullable=False)
    updated_at = db.Column(db.DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)

    user = db.relationship("User", backref=db.backref("confirmed_themes", lazy=True, cascade="all, delete-orphan"))

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "theme_key": self.theme_key,
            "theme_label": self.theme_label,
            "status": self.status,
            "source_type": self.source_type,
            "occurrence_count": self.occurrence_count,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class WellbeingInsight(db.Model):
    __tablename__ = "wellbeing_insights"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    period_days = db.Column(db.Integer, default=7, nullable=False)
    title = db.Column(db.String(255), nullable=False)
    summary = db.Column(db.Text, nullable=False)
    evidence_json = db.Column(db.Text, nullable=False)
    user_feedback = db.Column(db.String(32), nullable=True)  # useful, not_useful, corrected
    user_correction = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)
    invalidated_at = db.Column(db.DateTime, nullable=True, index=True)

    user = db.relationship("User", backref=db.backref("wellbeing_insights", lazy=True, cascade="all, delete-orphan"))

    def to_dict(self):
        import json
        try:
            ev = json.loads(self.evidence_json) if self.evidence_json else {}
        except Exception:
            ev = {}
        return {
            "id": self.id,
            "user_id": self.user_id,
            "period_days": self.period_days,
            "title": self.title,
            "summary": self.summary,
            "explanation": ev,
            "user_feedback": self.user_feedback,
            "user_correction": self.user_correction,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
