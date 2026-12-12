from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes.sessions import recommend_sessions
from app.db.base import Base
from app.db.models import AnalysisRun, Session, SessionRecentUsage, User


def test_recommendations_are_owned_capped_and_ranked_by_explicit_use_time():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    try:
        with factory() as db:
            owner = User(email="recommend-owner@example.test", hashed_password="test-only")
            other = User(email="recommend-other@example.test", hashed_password="test-only")
            db.add_all([owner, other])
            db.flush()

            sessions = []
            for index in range(7):
                item = Session(
                    user_id=owner.id,
                    name=f"Owner dataset {index}",
                    source_type="upload",
                    source_path=f"/private/{index}.csv",
                    status="ready",
                    dataset_meta={},
                )
                sessions.append(item)
                db.add(item)

            other_session = Session(
                user_id=other.id,
                name="Other user's dataset",
                source_type="upload",
                source_path="/private/other.csv",
                status="ready",
                dataset_meta={},
            )
            db.add(other_session)
            db.flush()

            base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
            for index, item in enumerate(sessions):
                db.add(SessionRecentUsage(
                    user_id=owner.id,
                    session_id=item.id,
                    last_used_at=base_time + timedelta(days=index),
                ))
                db.add(AnalysisRun(
                    session_id=item.id,
                    requested_by=owner.id,
                    status="succeeded",
                    created_at=base_time + timedelta(minutes=index),
                    updated_at=base_time + timedelta(minutes=index),
                ))
            for run_index in range(20):
                db.add(AnalysisRun(
                    session_id=other_session.id,
                    requested_by=other.id,
                    status="succeeded",
                    created_at=base_time + timedelta(minutes=run_index),
                    updated_at=base_time + timedelta(minutes=run_index),
                ))
            db.commit()

            recommendations = recommend_sessions(db, owner)

            assert len(recommendations) == 5
            assert len({item.id for item in recommendations}) == 5
            assert [item.id for item in recommendations] == [
                item.id for item in sessions[-1:-6:-1]
            ]
            assert all(item.id != other_session.id for item in recommendations)
    finally:
        engine.dispose()
