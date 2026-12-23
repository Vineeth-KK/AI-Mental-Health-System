# models/case_note.py
"""Case summary and notes model for authorized human counselors."""
from extensions import db
from datetime import datetime

class CaseSummary(db.Model):
    __tablename__ = "case_summaries"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    counselor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    title = db.Column(db.String(255), default="Longitudinal Wellbeing & Trauma Case Synthesis")
    overview = db.Column(db.Text, nullable=True)
    reported_concerns = db.Column(db.Text, nullable=True)
    recurring_patterns = db.Column(db.Text, nullable=True)
    changes_over_time = db.Column(db.Text, nullable=True)
    historical_events = db.Column(db.Text, nullable=True)
    risk_indicators = db.Column(db.Text, nullable=True)
    recommended_review = db.Column(db.Text, nullable=True)
    full_content = db.Column(db.Text, nullable=False)
    counselor_edits = db.Column(db.Text, nullable=True)
    status = db.Column(db.String(32), default="draft", nullable=False)  # draft, reviewed, approved
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    patient = db.relationship("User", foreign_keys=[user_id], backref=db.backref("case_summaries", lazy=True))
    counselor = db.relationship("User", foreign_keys=[counselor_id], backref=db.backref("authored_summaries", lazy=True))

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "counselor_id": self.counselor_id,
            "title": self.title,
            "overview": self.overview,
            "reported_concerns": self.reported_concerns,
            "recurring_patterns": self.recurring_patterns,
            "changes_over_time": self.changes_over_time,
            "historical_events": self.historical_events,
            "risk_indicators": self.risk_indicators,
            "recommended_review": self.recommended_review,
            "full_content": self.full_content,
            "counselor_edits": self.counselor_edits,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }

    def __repr__(self):
        return f"<CaseSummary #{self.id} patient_u{self.user_id} status={self.status}>"


class SupportHandoverRequest(db.Model):
    """Voluntary, consent-based AI-to-Human support handover request."""
    __tablename__ = "support_handover_requests"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    counselor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    status = db.Column(db.String(32), default="awaiting_review", nullable=False)  # submitted | awaiting_review | accepted | under_review | completed | cancelled
    user_concerns = db.Column(db.Text, nullable=False)
    selected_shares_json = db.Column(db.Text, nullable=False, default="{}")
    ai_summary_draft = db.Column(db.Text, nullable=False)
    user_edited_summary = db.Column(db.Text, nullable=False)
    user_approved_share = db.Column(db.Boolean, default=False, nullable=False)
    counselor_decision = db.Column(db.String(24), default="pending", nullable=False)  # pending | accepted | declined
    counselor_feedback = db.Column(db.Text, nullable=True)
    counselor_correction = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    def to_dict(self):
        import json
        try:
            shares = json.loads(self.selected_shares_json) if self.selected_shares_json else {}
        except Exception:
            shares = {}
        return {
            "id": self.id,
            "user_id": self.user_id,
            "counselor_id": self.counselor_id,
            "status": self.status,
            "user_concerns": self.user_concerns,
            "selected_shares": shares,
            "ai_summary_draft": self.ai_summary_draft,
            "user_edited_summary": self.user_edited_summary,
            "user_approved_share": self.user_approved_share,
            "counselor_decision": self.counselor_decision,
            "counselor_feedback": self.counselor_feedback,
            "counselor_correction": self.counselor_correction,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
