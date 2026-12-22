# services/db_migration.py
"""Additive schema migration utility.
Safely and idempotently verifies database tables and columns exist without deleting or altering existing data.
Works transparently on SQLite, PostgreSQL, and MySQL.
"""

import os
import logging
from sqlalchemy import inspect, text
from extensions import db

logger = logging.getLogger(__name__)

def run_additive_migrations(app):
    """Safely checks and adds any missing columns, indexes, or tables needed for features."""
    with app.app_context():
        try:
            # 1. Ensure all declared tables exist (import privacy, trace, memory, eval & intelligence models)
            import models.privacy  # noqa: F401
            import models.trace  # noqa: F401
            import models.memory  # noqa: F401
            import models.eval  # noqa: F401
            import models.intelligence  # noqa: F401
            import models.planning  # noqa: F401
            import models.voice  # noqa: F401
            db.create_all()

            inspector = inspect(db.engine)
            existing_tables = inspector.get_table_names()
            dialect_name = db.engine.dialect.name
            ts_type = "TIMESTAMP" if dialect_name == "postgresql" else "DATETIME"

            with db.engine.connect() as conn:
                # 2. Check chat_messages for conversational distress columns
                if "chat_messages" in existing_tables:
                    chat_cols = [c["name"] for c in inspector.get_columns("chat_messages")]
                    if "distress_score" not in chat_cols:
                        conn.execute(text("ALTER TABLE chat_messages ADD COLUMN distress_score FLOAT"))
                        logger.info("Added distress_score column to chat_messages")
                    if "sentiment" not in chat_cols:
                        conn.execute(text("ALTER TABLE chat_messages ADD COLUMN sentiment VARCHAR(32)"))
                        logger.info("Added sentiment column to chat_messages")
                    if "detected_emotions" not in chat_cols:
                        conn.execute(text("ALTER TABLE chat_messages ADD COLUMN detected_emotions VARCHAR(255)"))
                        logger.info("Added detected_emotions column to chat_messages")
                    if "input_modality" not in chat_cols:
                        conn.execute(text("ALTER TABLE chat_messages ADD COLUMN input_modality VARCHAR(16) DEFAULT 'text'"))
                    if "language_code" not in chat_cols:
                        conn.execute(text("ALTER TABLE chat_messages ADD COLUMN language_code VARCHAR(16) DEFAULT 'en'"))
                    if "speech_provider" not in chat_cols:
                        conn.execute(text("ALTER TABLE chat_messages ADD COLUMN speech_provider VARCHAR(32)"))
                    if "transcription_ms" not in chat_cols:
                        conn.execute(text("ALTER TABLE chat_messages ADD COLUMN transcription_ms FLOAT"))

                # 3. Check users for role column and password_hash length compatibility
                if "users" in existing_tables:
                    user_col_info = {c["name"]: c for c in inspector.get_columns("users")}
                    if "role" not in user_col_info:
                        conn.execute(text("ALTER TABLE users ADD COLUMN role VARCHAR(20) DEFAULT 'user'"))
                        logger.info("Added role column to users")
                    pw_col = user_col_info.get("password_hash")
                    pw_len = getattr(pw_col["type"], "length", None) if pw_col else None
                    if pw_len is not None and pw_len < 256:
                        if dialect_name == "postgresql":
                            conn.execute(text("ALTER TABLE users ALTER COLUMN password_hash TYPE VARCHAR(256)"))
                            logger.info("Widened users.password_hash to VARCHAR(256) on PostgreSQL")
                        elif dialect_name == "mysql":
                            conn.execute(text("ALTER TABLE users MODIFY COLUMN password_hash VARCHAR(256) NOT NULL"))
                            logger.info("Widened users.password_hash to VARCHAR(256) on MySQL")

                # 4. Check alerts for counselor review columns
                if "alerts" in existing_tables:
                    alert_cols = [c["name"] for c in inspector.get_columns("alerts")]
                    if "status" not in alert_cols:
                        conn.execute(text("ALTER TABLE alerts ADD COLUMN status VARCHAR(32) DEFAULT 'unresolved'"))
                        logger.info("Added status column to alerts")
                    if "counselor_notes" not in alert_cols:
                        conn.execute(text("ALTER TABLE alerts ADD COLUMN counselor_notes TEXT"))
                        logger.info("Added counselor_notes column to alerts")
                    if "reviewed_by" not in alert_cols:
                        conn.execute(text("ALTER TABLE alerts ADD COLUMN reviewed_by INTEGER"))
                        logger.info("Added reviewed_by column to alerts")
                    if "reviewed_at" not in alert_cols:
                        conn.execute(text(f"ALTER TABLE alerts ADD COLUMN reviewed_at {ts_type}"))
                        logger.info(f"Added reviewed_at column ({ts_type}) to alerts")

                conn.commit()
                logger.info("Additive database migrations verified successfully.")
        except Exception as mig_err:
            logger.warning(f"Additive migration notice: {mig_err}")

        # 5. Auto-seed default demo accounts ONLY on fresh/empty local dev database (never in production)
        is_prod = (
            app.config.get("APP_ENV") == "production"
            or bool(app.config.get("is_cloud_env"))
            or bool(os.getenv("RENDER"))
        )
        allow_demo_seed = (not is_prod) or (os.getenv("ALLOW_DEMO_SEED", "").strip().lower() == "true")
        if not app.config.get("TESTING") and allow_demo_seed:
            try:
                from models.user import User
                if User.query.first() is None:
                    demo_user = User(username="DemoUser", email="demo@example.com", role="user")
                    demo_user.set_password("password123")
                    counselor_user = User(username="CounselorSarah", email="counselor@careai.com", role="counselor")
                    counselor_user.set_password("password123")
                    admin_user = User(username="AdminCareAI", email="admin@careai.com", role="admin", is_admin=True)
                    admin_user.set_password("password123")
                    db.session.add_all([demo_user, counselor_user, admin_user])
                    db.session.commit()
                    logger.info("Automatically seeded default demo accounts for fresh database.")
            except Exception as seed_err:
                db.session.rollback()
                logger.warning(f"Initial user auto-seeding skipped: {seed_err}")
