"""Focused coverage for the owner-scoped Playground batch CSV adapter."""
from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

from app.api.routes import predict as predict_routes
from app.config.settings import settings
from app.core.model_feature_schema import make_stored_feature_schema
from app.schemas.predict import PredictResponse


def _route_model(*, owner="owner-1"):
    model = SimpleNamespace(
        id="model-version-1",
        experiment_id="experiment-1",
        schema_json=make_stored_feature_schema(
            {
                "amount": "float64",
                "segment": "object",
                "active": "bool",
                "event_date": "object",
            },
            SimpleNamespace(named_steps={"prep": SimpleNamespace(date_columns_=["event_date"])}),
        ),
        model_name="CSV model",
    )
    return model, owner


def _configure_route(monkeypatch, model, *, session_owner="owner-1", predict_records=None):
    monkeypatch.setattr(predict_routes, "get_model_version", lambda *_: model)
    monkeypatch.setattr(
        predict_routes,
        "get_experiment",
        lambda *_: SimpleNamespace(id=model.experiment_id, session_id="session-1"),
    )
    monkeypatch.setattr(
        predict_routes,
        "get_session",
        lambda *_: SimpleNamespace(id="session-1", user_id=session_owner),
    )
    predict_call = predict_records or Mock(side_effect=lambda model_id, records, *_args, **_kwargs: PredictResponse(
        predictions=[f"label-{record['amount']}" for record in records],
        probabilities=[[0.25, 0.75] for _ in records],
        class_labels=["no", "yes"],
        model_version_id=model_id,
        model_name="CSV model",
    ))
    monkeypatch.setattr(predict_routes, "_predict_records", predict_call)
    return predict_call


def _upload(contents: bytes, filename="batch.csv") -> UploadFile:
    return UploadFile(filename=filename, file=BytesIO(contents))


def _call_route(upload: UploadFile, *, model_id="model-version-1", user_id="owner-1"):
    return predict_routes.predict_csv_batch(
        model_id,
        object(),
        SimpleNamespace(id=user_id),
        upload,
    )


def _valid_csv() -> bytes:
    return (
        "amount,segment,active,event_date,notes\n"
        "1.5,north,true,2024-01-01,keep this extra value\n"
        "2.0,south,false,2024-01-02,keep this too\n"
    ).encode()


def test_valid_batch_csv_uses_one_batch_call_and_preserves_row_order_and_extras(monkeypatch):
    model, _ = _route_model()
    predict_call = _configure_route(monkeypatch, model)
    upload = _upload(_valid_csv())

    response = _call_route(upload)

    assert response.total_rows == 2
    assert response.successful_rows == 2
    assert response.failed_rows == 0
    assert response.input_columns[-1] == "notes"
    assert response.ignored_columns == ["notes"]
    assert [row.row_number for row in response.rows] == [1, 2]
    assert [row.prediction for row in response.rows] == ["label-1.5", "label-2.0"]
    assert response.rows[0].probabilities == [0.25, 0.75]
    assert response.class_labels == ["no", "yes"]
    predict_call.assert_called_once()
    inferred_records = predict_call.call_args.args[1]
    assert len(inferred_records) == 2
    assert all("notes" not in record for record in inferred_records)
    assert inferred_records[0]["active"] is True
    assert inferred_records[1]["active"] is False
    assert upload.file.closed


def test_invalid_numeric_and_date_rows_are_isolated_from_valid_batch_rows(monkeypatch):
    model, _ = _route_model()
    predict_call = _configure_route(monkeypatch, model)
    upload = _upload((
        "amount,segment,active,event_date,notes\n"
        "not-a-number,north,true,2024-01-01,bad numeric\n"
        "2.0,south,false,2024-01-02,good\n"
        "3.0,east,true,not-a-date,bad date\n"
        "4.0,west,false,2024-01-04,good too\n"
    ).encode())

    response = _call_route(upload)

    assert response.total_rows == 4
    assert response.successful_rows == 2
    assert response.failed_rows == 2
    assert [row.status for row in response.rows] == ["error", "success", "error", "success"]
    assert response.rows[0].row_number == 1
    assert "Numeric features" in response.rows[0].error
    assert response.rows[2].row_number == 3
    assert "valid date" in response.rows[2].error
    predict_call.assert_called_once()
    assert [record["amount"] for record in predict_call.call_args.args[1]] == [2.0, 4.0]
    assert upload.file.closed


def test_missing_columns_reject_file_and_report_missing_and_unexpected_names(monkeypatch):
    model, _ = _route_model()
    predict_call = _configure_route(monkeypatch, model)
    upload = _upload(b"amount,segment,extra\n1,north,x\n")

    with pytest.raises(HTTPException) as exc_info:
        _call_route(upload)

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail["missing_columns"] == ["active", "event_date"]
    assert exc_info.value.detail["unexpected_columns"] == ["extra"]
    predict_call.assert_not_called()
    assert upload.file.closed


def test_ragged_csv_row_is_reported_without_dropping_valid_rows(monkeypatch):
    model, _ = _route_model()
    predict_call = _configure_route(monkeypatch, model)
    upload = _upload((
        "amount,segment,active,event_date\n"
        "1.0,north,true,2024-01-01\n"
        "2.0,south,false\n"
        "3.0,east,true,2024-01-03\n"
    ).encode())

    response = _call_route(upload)

    assert [row.status for row in response.rows] == ["success", "error", "success"]
    assert response.rows[1].row_number == 2
    assert "same number of cells" in response.rows[1].error
    predict_call.assert_called_once()
    assert len(predict_call.call_args.args[1]) == 2
    assert upload.file.closed


def test_foreign_model_is_rejected_before_prediction_and_upload_is_closed(monkeypatch):
    model, _ = _route_model()
    predict_call = _configure_route(monkeypatch, model, session_owner="another-user")
    upload = _upload(_valid_csv())

    with pytest.raises(HTTPException) as exc_info:
        _call_route(upload)

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Model version not found."
    predict_call.assert_not_called()
    assert upload.file.closed


def test_unknown_model_version_is_rejected_and_upload_is_closed(monkeypatch):
    monkeypatch.setattr(predict_routes, "get_model_version", lambda *_: None)
    predict_call = Mock()
    monkeypatch.setattr(predict_routes, "_predict_records", predict_call)
    upload = _upload(_valid_csv())

    with pytest.raises(HTTPException) as exc_info:
        _call_route(upload, model_id="missing-version")

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Model version not found."
    predict_call.assert_not_called()
    assert upload.file.closed


def test_upload_size_limit_is_enforced_and_file_handle_is_cleaned(monkeypatch):
    model, _ = _route_model()
    _configure_route(monkeypatch, model)
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_MB", 0)
    upload = _upload(b"amount,segment,active,event_date\n")

    with pytest.raises(HTTPException) as exc_info:
        _call_route(upload)

    assert exc_info.value.status_code == 413
    assert upload.file.closed


def test_row_count_limit_is_enforced_before_inference(monkeypatch):
    model, _ = _route_model()
    predict_call = _configure_route(monkeypatch, model)
    monkeypatch.setattr(predict_routes, "_MAX_PREDICT_RECORDS", 2)
    upload = _upload((
        "amount,segment,active,event_date\n"
        "1,north,true,2024-01-01\n"
        "2,south,false,2024-01-02\n"
        "3,east,true,2024-01-03\n"
    ).encode())

    with pytest.raises(HTTPException) as exc_info:
        _call_route(upload)

    assert exc_info.value.status_code == 413
    predict_call.assert_not_called()
    assert upload.file.closed


def test_batch_model_failure_returns_row_errors_without_exposing_internal_details(monkeypatch):
    model, _ = _route_model()
    failure = Mock(side_effect=HTTPException(status_code=500, detail="internal stack path"))
    _configure_route(monkeypatch, model, predict_records=failure)
    upload = _upload(_valid_csv())

    response = _call_route(upload)

    assert response.successful_rows == 0
    assert response.failed_rows == 2
    assert all(row.status == "error" for row in response.rows)
    assert all("internal stack path" not in row.error for row in response.rows)
    assert upload.file.closed
