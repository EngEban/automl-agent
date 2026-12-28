from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import crud
from app.db.base import Base
from app.db.models import AnalysisRun, DatasetVersion, User
from app.services import dataset_version_service


def _store():
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="v-owner@example.test", hashed_password="x")
        other = User(email="v-other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.commit()
        return factory, owner.id, other.id


def test_tabular_and_image_versions_lineage_and_run_traceability():
    factory, owner_id, other_id = _store()
    with factory() as db:
        tabular = crud.create_session(db, user_id=owner_id, name="tab", modality="tabular", source_type="upload", source_path="/tmp/a.csv", dataset_meta={"rows": 3})
        image = crud.create_session(db, user_id=owner_id, name="img", modality="image", source_type="image_zip", source_path="/tmp/images", dataset_meta={"image": {"dataset_fingerprint": "a" * 64}})
        assert tabular.current_dataset_version_id and image.current_dataset_version_id
        first = db.get(DatasetVersion, tabular.current_dataset_version_id)
        tabular.dataset_meta = {"rows": 4}
        db.commit()
        second = dataset_version_service.create_version(db, tabular)
        assert second.version_number == 2 and second.parent_version_id == first.id
        assert first.metadata_json["dataset_meta"] == {"rows": 3}
        assert dataset_version_service.list_versions(db, session_id=tabular.id, user_id=other_id) == []
        run = crud.create_run(db, session_id=image.id, requested_by=owner_id, status="queued", config_json={})
        assert run.dataset_version_id == image.current_dataset_version_id
        experiment = crud.create_experiment(db, run_id=run.id, session_id=image.id, name="exp", config_json={})
        assert experiment.dataset_version_id == run.dataset_version_id
        assert db.scalar(select(AnalysisRun.dataset_version_id).where(AnalysisRun.id == run.id)) == run.dataset_version_id
