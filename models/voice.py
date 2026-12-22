# models/voice.py
"""Database model for Phase 6: Voice & Multilingual Companion Preferences.
Never stores raw audio recordings by default.
"""

from datetime import datetime, timezone
from extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


class VoicePreference(db.Model):
    __tablename__ = "voice_preferences"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), unique=True, nullable=False, index=True)
    preferred_language = db.Column(db.String(16), nullable=False, default="en")  # en | ml | hi
    auto_detect_language = db.Column(db.Boolean, nullable=False, default=True)
    auto_play_tts = db.Column(db.Boolean, nullable=False, default=False)
    playback_speed = db.Column(db.Float, nullable=False, default=1.0)
    speech_provider = db.Column(db.String(32), nullable=False, default="browser_webspeech")
    updated_at = db.Column(db.DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)

    def to_dict(self):
        return {
            "user_id": self.user_id,
            "preferred_language": self.preferred_language,
            "auto_detect_language": self.auto_detect_language,
            "auto_play_tts": self.auto_play_tts,
            "playback_speed": self.playback_speed,
            "speech_provider": self.speech_provider,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
