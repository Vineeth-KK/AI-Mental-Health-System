# models/privacy.py
"""Privacy, consent, retention, counselor access scope, and audit log models."""

from datetime import datetime, timezone
from extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


class UserConsent(db.Model):
    __tablename__ = "user_consents"
    __table_args__ = (
        db.UniqueConstraint("user_id", "scope", name="uq_user_consent_scope"),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    scope = db.Column(db.String(64), nullable=False)
    granted = db.Column(db.Boolean, default=False, nullable=False)
    purpose = db.Column(db.String(255), nullable=False)
    version = db.Column(db.String(32), default="1.0", nullable=False)
    updated_at = db.Column(db.DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)
    withdrawn_at = db.Column(db.DateTime, nullable=True)

    user = db.relationship("User", backref=db.backref("consents", lazy=True, cascade="all, delete-orphan"))

    def to_dict(self):
        return {
            "scope": self.scope,
            "granted": bool(self.granted),
            "purpose": self.purpose,
            "version": self.version,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "withdrawn_at": self.withdrawn_at.isoformat() if self.withdrawn_at else None,
        }


class ConsentHistory(db.Model):
    __tablename__ = "consent_history"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    scope = db.Column(db.String(64), nullable=False)
    action = db.Column(db.String(32), nullable=False)  # "granted" or "withdrawn"
    purpose = db.Column(db.String(255), nullable=False)
    version = db.Column(db.String(32), default="1.0", nullable=False)
    recorded_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)

    user = db.relationship("User", backref=db.backref("consent_history", lazy=True, cascade="all, delete-orphan"))

    def to_dict(self):
        return {
            "id": self.id,
            "scope": self.scope,
            "action": self.action,
            "purpose": self.purpose,
            "version": self.version,
            "recorded_at": self.recorded_at.isoformat() if self.recorded_at else None,
        }


class AuditLog(db.Model):
    """Append-only audit trail storing metadata only (never raw journals, chats, or secrets)."""
    __tablename__ = "audit_logs"

    id = db.Column(db.Integer, primary_key=True)
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    subject_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    action = db.Column(db.String(64), nullable=False, index=True)
    resource_type = db.Column(db.String(64), nullable=False)
    resource_id = db.Column(db.Integer, nullable=True)
    purpose = db.Column(db.String(255), nullable=True)
    result = db.Column(db.String(32), default="success", nullable=False)  # success, denied, error
    details = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False, index=True)

    actor = db.relationship("User", foreign_keys=[actor_id])
    subject = db.relationship("User", foreign_keys=[subject_id])

    def to_dict(self):
        return {
            "id": self.id,
            "actor_id": self.actor_id,
            "subject_id": self.subject_id,
            "action": self.action,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "purpose": self.purpose,
            "result": self.result,
            "details": self.details,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class RetentionPolicy(db.Model):
    __tablename__ = "retention_policies"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), unique=True, nullable=False, index=True)
    chat_retention_days = db.Column(db.Integer, nullable=True)
    journal_retention_days = db.Column(db.Integer, nullable=True)
    auto_expire_enabled = db.Column(db.Boolean, default=False, nullable=False)
    updated_at = db.Column(db.DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)

    user = db.relationship("User", backref=db.backref("retention_policy", uselist=False, lazy=True, cascade="all, delete-orphan"))

    def to_dict(self):
        return {
            "chat_retention_days": self.chat_retention_days,
            "journal_retention_days": self.journal_retention_days,
            "auto_expire_enabled": bool(self.auto_expire_enabled),
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class CounselorAccessScope(db.Model):
    """Optional counselor-specific access scoping; if no active row exists, routine consent applies to authorized counselors."""
    __tablename__ = "counselor_access_scopes"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    counselor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow, nullable=False)
    revoked_at = db.Column(db.DateTime, nullable=True)

    patient = db.relationship("User", foreign_keys=[patient_id])
    counselor = db.relationship("User", foreign_keys=[counselor_id])
