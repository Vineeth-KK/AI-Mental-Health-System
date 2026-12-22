# models/memory.py
"""Consent-based long-term AI memory model (strictly isolated per user)."""

from datetime import datetime, timezone
from extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


class UserMemory(db.Model):
    __tablename__ = "user_memories"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    category = db.Column(db.String(64), nullable=False)  # preference, wellbeing_activity, recurring_concern, approved_summary, goal, context
    content = db.Column(db.Text, nullable=False)
    source_type = db.Column(db.String(32), default="user_stated", nullable=False)  # user_stated, user_confirmed, ai_summary
    source_ref = db.Column(db.String(128), nullable=True, index=True)  # e.g. "journal:12" or "chat:45"
    consent_granted = db.Column(db.Boolean, default=True, nullable=False)
    user_confirmed = db.Column(db.Boolean, default=False, nullable=False)
    embedding_json = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)
    last_used_at = db.Column(db.DateTime, nullable=True)
    expires_at = db.Column(db.DateTime, nullable=True, index=True)
    deleted_at = db.Column(db.DateTime, nullable=True, index=True)

    user = db.relationship("User", backref=db.backref("memories", lazy=True, cascade="all, delete-orphan"))

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "category": self.category,
            "content": self.content,
            "source_type": self.source_type,
            "source_ref": self.source_ref,
            "consent_granted": bool(self.consent_granted),
            "user_confirmed": bool(self.user_confirmed),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_used_at": self.last_used_at.isoformat() if self.last_used_at else None,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
        }
