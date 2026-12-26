import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import AnalysisRun, RunEvent, User
from app.services import image_automl_service, image_dataset_service, image_import_service, session_service


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="adaptive@example.test", hashed_password="x")
        db.add(owner)
        db.commit()
        owner_id = owner.id
        storage = tmp_path / "storage"
        (storage / "sessions").mkdir(parents=True)
        (storage / "uploads").mkdir(parents=True)
        monkeypatch.setattr(settings, "STORAGE_DIR", storage)
        monkeypatch.setattr(settings, "UPLOAD_DIR", storage / "uploads")
        monkeypatch.setattr(session_service, "SESSIONS_DIR", storage / "sessions")
        monkeypatch.setattr(image_dataset_service, "SESSIONS_DIR", storage / "sessions")
        session = image_import_service.create_image_sample_session(db, user_id=owner_id, name="sample")
        return factory, owner_id, session.id


def test_optuna_suggestion_is_bounded_and_history_aware():
    first = image_automl_service.suggest_adaptive_params([], seed=42)
    second = image_automl_service.suggest_adaptive_params([(first, 0.5)], seed=43)
    for params in (first, second):
        assert params["architecture"] in {"resnet18", "mobilenet_v3_small", "efficientnet_b0"}
        assert 1e-4 <= params["learning_rate"] <= 5e-3
        assert params["batch_size"] in {8, 16, 32}


def test_adaptive_search_advances_and_cancels(store):
    factory, owner_id, session_id = store
    dispatched = []
    with factory() as db:
        from app.db.models import Session as SessionModel
        session = db.get(SessionModel, session_id)
        created = image_automl_service.create_adaptive_search(
            db, session=session, user_id=owner_id, max_trials=3, epochs=2,
            image_size=64, dispatch=dispatched.append,
        )
        assert created["budget"]["max_trials"] == 3 and len(dispatched) == 1
        run = db.get(AnalysisRun, created["runs"][0]["run_id"])
        run.status = "completed"
        db.add(RunEvent(run_id=run.id, sequence=99, event_type="image.evaluation",
                        payload={"macro_f1": 0.75, "accuracy": 0.8,
                                 "evaluated_on": "test",
                                 "selection_split": "val",
                                 "selection": {"evaluated_on": "val",
                                               "macro_f1": 0.7,
                                               "accuracy": 0.75,
                                               "sample_count": 4}}))
        db.commit()
        advanced = image_automl_service.advance_adaptive_search(db, run, dispatch=dispatched.append)
        assert advanced["state"] == "running" and advanced["trial_index"] == 1
        cancelled = image_automl_service.cancel_adaptive_search(
            db, user_id=owner_id, search_id=created["search_id"])
        assert cancelled["state"] == "cancelled" and cancelled["cancelled_run_ids"]
