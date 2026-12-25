from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import crud
from app.db.models import AnalysisRun, Base, Session, User


def test_count_active_runs_for_user():
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        user = User(email="quota@example.test", hashed_password="x", is_active=True)
        db.add(user)
        db.commit()
        db.refresh(user)
        session = Session(user_id=user.id, name="d", source_type="upload", source_path="x")
        db.add(session)
        db.commit()
        db.refresh(session)
        for status in ("queued", "running", "succeeded", "failed"):
            db.add(AnalysisRun(session_id=session.id, requested_by=user.id, status=status, config_json={}))
        db.commit()
        assert crud.count_active_runs_for_user(db, user.id) == 2
