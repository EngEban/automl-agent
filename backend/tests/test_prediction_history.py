from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.orm import configure_mappers, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import prediction_history as history_routes
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    Experiment,
    ModelVersion,
    PredictionHistoryModelResult,
    PredictionHistoryOperation,
    Session as DatasetSession,
    User,
)
from app.schemas.prediction_history import PredictionHistoryCreate


@pytest.fixture
def history_store():
    configure_mappers()
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="prediction-history-owner@example.test", hashed_password="test")
        foreign = User(email="prediction-history-foreign@example.test", hashed_password="test")
        empty = User(email="prediction-history-empty@example.test", hashed_password="test")
        db.add_all([owner, foreign, empty])
        db.flush()

        owner_session = DatasetSession(
            user_id=owner.id,
            name="Owner dataset",
            source_type="upload",
            source_path="private-training-file.csv",
        )
        foreign_session = DatasetSession(
            user_id=foreign.id,
            name="Foreign dataset",
            source_type="upload",
            source_path="foreign-training-file.csv",
        )
        db.add_all([owner_session, foreign_session])
        db.flush()

        owner_run = AnalysisRun(
            session_id=owner_session.id,
            requested_by=owner.id,
            status="completed",
            config_json={},
        )
        foreign_run = AnalysisRun(
            session_id=foreign_session.id,
            requested_by=foreign.id,
            status="completed",
            config_json={},
        )
        db.add_all([owner_run, foreign_run])
        db.flush()

        owner_experiment = Experiment(
            run_id=owner_run.id,
            session_id=owner_session.id,
            name="Owner experiment",
            config_json={},
        )
        foreign_experiment = Experiment(
            run_id=foreign_run.id,
            session_id=foreign_session.id,
            name="Foreign experiment",
            config_json={},
        )
        db.add_all([owner_experiment, foreign_experiment])
        db.flush()

        owner_model = ModelVersion(
            experiment_id=owner_experiment.id,
            version=1,
            model_name="Owner classifier",
            artifact_uri="private/artifact/path.joblib",
            schema_json={"feature": "object"},
            metrics_json={},
            parameters_json={},
            lifecycle_status="candidate",
        )
        owner_model_second = ModelVersion(
            experiment_id=owner_experiment.id,
            version=2,
            model_name="Owner classifier",
            artifact_uri="private/second-artifact/path.joblib",
            schema_json={"feature": "object"},
            metrics_json={},
            parameters_json={},
            lifecycle_status="archived",
        )
        foreign_model = ModelVersion(
            experiment_id=foreign_experiment.id,
            version=1,
            model_name="Foreign model",
            artifact_uri="foreign/artifact/path.joblib",
            schema_json={"feature": "object"},
            metrics_json={},
            parameters_json={},
            lifecycle_status="candidate",
        )
        db.add_all([owner_model, owner_model_second, foreign_model])
        db.commit()
        store = SimpleNamespace(
            factory=factory,
            engine=engine,
            owner_id=owner.id,
            foreign_id=foreign.id,
            empty_id=empty.id,
            owner_model_id=owner_model.id,
            owner_model_second_id=owner_model_second.id,
            foreign_model_id=foreign_model.id,
        )
    try:
        yield store
    finally:
        engine.dispose()


def _single_payload(model_id: str, *, prediction: str = "class-A") -> PredictionHistoryCreate:
    return PredictionHistoryCreate.model_validate({
        "operation_type": "single",
        "status": "success",
        "duration_ms": 18,
        "models": [{
            "model_version_id": model_id,
            "status": "success",
            "duration_ms": 18,
            "result": {"prediction": prediction},
        }],
    })


def _create(db, store, payload: PredictionHistoryCreate, owner_id: str | None = None):
    return history_routes.create_history(
        payload,
        db,
        SimpleNamespace(id=owner_id or store.owner_id),
    )


def test_single_prediction_history_persists_result_without_inputs_or_credentials(history_store):
    with history_store.factory() as db:
        created = _create(db, history_store, _single_payload(history_store.owner_model_id))
        stored = db.get(PredictionHistoryOperation, created.id)

        assert created.operation_type == "single"
        assert created.models[0].model_version_id == history_store.owner_model_id
        assert created.models[0].result.prediction == "class-A"
        assert created.duration_ms == 18
        assert stored.summary_json == {"_source": "client_reported"}
        assert "input" not in str(stored.summary_json).casefold()
        assert "artifact" not in str(stored.models[0].model_name).casefold()
        assert stored.models[0].result_json == {"prediction": "class-A"}


def test_comparison_is_one_operation_with_ordered_model_results_and_probabilities(history_store):
    payload = PredictionHistoryCreate.model_validate({
        "operation_type": "comparison",
        "status": "success",
        "duration_ms": 75,
        "models": [
            {
                "model_version_id": history_store.owner_model_id,
                "status": "success",
                "duration_ms": 41,
                "result": {
                    "prediction": "yes",
                    "class_labels": ["no", "yes"],
                    "probabilities": [0.2, 0.8],
                },
            },
            {
                "model_version_id": history_store.owner_model_second_id,
                "status": "success",
                "duration_ms": 34,
                "result": {"prediction": "no"},
            },
        ],
    })
    with history_store.factory() as db:
        created = _create(db, history_store, payload)
        assert created.operation_type == "comparison"
        assert created.status == "success"
        assert [item.model_version_id for item in created.models] == [
            history_store.owner_model_id,
            history_store.owner_model_second_id,
        ]
        assert created.models[0].result.probabilities == [0.2, 0.8]
        assert created.models[0].result.class_labels == ["no", "yes"]
        assert created.models[1].result.prediction == "no"


def test_batch_history_stores_summary_only_and_survives_model_deletion(history_store):
    payload = PredictionHistoryCreate.model_validate({
        "operation_type": "batch",
        "status": "partial",
        "duration_ms": 1600,
        "batch_summary": {"total_rows": 5, "successful_rows": 3, "failed_rows": 2},
        "models": [{
            "model_version_id": history_store.owner_model_id,
            "status": "success",
            "duration_ms": 1600,
        }],
    })
    with history_store.factory() as db:
        created = _create(db, history_store, payload)
        operation_id = created.id
        stored = db.get(PredictionHistoryOperation, operation_id)
        assert stored.summary_json == {"total_rows": 5, "successful_rows": 3, "failed_rows": 2, "_source": "client_reported"}
        assert stored.models[0].result_json is None
        assert "CSV" not in str(stored.summary_json)
        model = db.get(ModelVersion, history_store.owner_model_id)
        model.lifecycle_status = "archived"
        db.commit()
        db.delete(model)
        db.commit()

        detail = history_routes.get_history_detail(
            operation_id,
            db,
            SimpleNamespace(id=history_store.owner_id),
        )
        assert detail.models[0].model_version_id == history_store.owner_model_id
        assert detail.models[0].model_name == "Owner classifier"
        assert detail.batch_summary.successful_rows == 3


def test_history_listing_filters_operation_and_model_and_paginates(history_store):
    with history_store.factory() as db:
        _create(db, history_store, _single_payload(history_store.owner_model_id))
        _create(db, history_store, _single_payload(history_store.owner_model_second_id, prediction="other"))
        comparison = PredictionHistoryCreate.model_validate({
            "operation_type": "comparison",
            "status": "partial",
            "models": [
                {
                    "model_version_id": history_store.owner_model_id,
                    "status": "success",
                    "result": {"prediction": "yes"},
                },
                {
                    "model_version_id": history_store.owner_model_second_id,
                    "status": "failed",
                    "error_code": "prediction_failed",
                },
            ],
        })
        _create(db, history_store, comparison)

        page = history_routes.get_history(
            db,
            SimpleNamespace(id=history_store.owner_id),
            page=1,
            page_size=2,
            operation_type="single",
            model_version_id=None,
        )
        filtered = history_routes.get_history(
            db,
            SimpleNamespace(id=history_store.owner_id),
            page=1,
            page_size=20,
            operation_type="comparison",
            model_version_id=history_store.owner_model_second_id,
        )
        model_page = history_routes.get_history_model_versions(
            db,
            SimpleNamespace(id=history_store.owner_id),
            page=1,
            page_size=100,
        )

        assert page.total == 2
        assert page.page_size == 2
        assert len(page.items) == 2
        assert filtered.total == 1
        assert filtered.items[0].operation_type == "comparison"
        assert model_page.total == 2
        assert {item.model_version_id for item in model_page.items} == {
            history_store.owner_model_id,
            history_store.owner_model_second_id,
        }


def test_history_list_detail_and_delete_are_owner_scoped(history_store):
    with history_store.factory() as db:
        created = _create(db, history_store, _single_payload(history_store.owner_model_id))
        foreign_list = history_routes.get_history(
            db,
            SimpleNamespace(id=history_store.foreign_id),
            page=1,
            page_size=20,
            operation_type=None,
            model_version_id=None,
        )
        assert foreign_list.total == 0
        with pytest.raises(HTTPException) as detail_error:
            history_routes.get_history_detail(
                created.id,
                db,
                SimpleNamespace(id=history_store.foreign_id),
            )
        assert detail_error.value.status_code == 404
        with pytest.raises(HTTPException) as delete_error:
            history_routes.delete_history(
                created.id,
                db,
                SimpleNamespace(id=history_store.foreign_id),
            )
        assert delete_error.value.status_code == 404
        assert db.get(PredictionHistoryOperation, created.id) is not None

        response = history_routes.delete_history(
            created.id,
            db,
            SimpleNamespace(id=history_store.owner_id),
        )
        assert response.status_code == 204
        assert db.get(PredictionHistoryOperation, created.id) is None
        assert db.query(PredictionHistoryModelResult).count() == 0


def test_foreign_model_versions_cannot_be_written_to_history(history_store):
    with history_store.factory() as db:
        with pytest.raises(HTTPException) as exc_info:
            _create(db, history_store, _single_payload(history_store.foreign_model_id))
        assert exc_info.value.status_code == 404
        assert db.query(PredictionHistoryOperation).count() == 0


@pytest.mark.parametrize("forbidden", [
    {"input": {"secret_feature": "private"}},
    {"raw_inputs": [{"secret_feature": "private"}]},
    {"csv_contents": "private,csv,data"},
    {"access_token": "credential-value"},
    {"artifact_uri": "C:/private/model.joblib"},
])
def test_history_write_contract_rejects_input_files_credentials_and_paths(history_store, forbidden):
    payload = {
        "operation_type": "single",
        "status": "success",
        "models": [{
            "model_version_id": history_store.owner_model_id,
            "status": "success",
            "result": {"prediction": "class-A"},
        }],
        **forbidden,
    }
    with pytest.raises(ValidationError):
        PredictionHistoryCreate.model_validate(payload)


def test_failed_single_operation_requires_a_safe_error_code(history_store):
    with pytest.raises(ValidationError):
        PredictionHistoryCreate.model_validate({
            "operation_type": "single",
            "status": "failed",
            "models": [{
                "model_version_id": history_store.owner_model_id,
                "status": "failed",
                "error_message": "private backend traceback",
            }],
        })
