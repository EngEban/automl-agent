from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from app.services.run_public_view import (
    to_public_chat_messages,
    to_public_run_event,
    to_public_run_status,
)


def test_public_run_event_maps_internal_type_stage_and_message_without_mutating_record():
    persisted = SimpleNamespace(
        id="event-1",
        run_id="run-1",
        sequence=3,
        event_type="report.failed",
        step="generate_report",
        progress_percent=65,
        message="generate_report failed at /srv/private/report.pdf",
        payload={"success": False, "report_path": "/srv/private/report.pdf", "api_key": "secret"},
        created_at=datetime.now(timezone.utc),
    )

    public = to_public_run_event(persisted)

    assert public.event_type == "stage.failed"
    assert public.step == "report"
    assert public.message == "This stage could not be completed."
    assert public.payload == {"success": False}
    assert persisted.event_type == "report.failed"
    assert persisted.payload["api_key"] == "secret"


def test_public_run_status_hides_raw_step_and_error_and_includes_validated_response():
    run = SimpleNamespace(
        id="22222222-2222-2222-2222-222222222222",
        session_id="11111111-1111-1111-1111-111111111111",
        status="failed",
        current_step="train_models",
        progress_percent=40,
        message="train_models failed at C:\\private\\model.pkl",
        error_message="Traceback: api_key=secret",
        error_code="provider_authentication_failed",
        user_response_json={
            "outcome": "failed",
            "summary": "The saved provider setup could not authenticate.",
            "achievements": [],
            "results": [],
            "limitations": [],
            "next_action": "Review the saved provider setup.",
        },
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
    )

    public = to_public_run_status(run, event_sequence=5, provider_attributions=[])

    assert public.current_step == "training"
    assert public.message == "The saved provider setup could not authenticate."
    assert public.error_message == "The saved provider setup could not authenticate."
    assert public.error_code is None
    assert public.user_response.outcome == "failed"
    assert public.event_sequence == 5


def test_public_run_response_sanitizes_persisted_user_text_and_rejects_unsafe_links():
    run = SimpleNamespace(
        id="run-1",
        session_id="session-1",
        status="failed",
        current_step="train_models",
        progress_percent=40,
        message="Internal status",
        error_message="Private error",
        error_code="private_code",
        user_response_json={
            "outcome": "failed",
            "summary": "Failed at C:\\private\\worker.py with api_key=private-value.",
            "achievements": ["Saved to /srv/app/model.pkl"],
            "results": [{
                "label": "View results",
                "href": "/workspace/results?session_id=11111111-1111-1111-1111-111111111111&run_id=22222222-2222-2222-2222-222222222222",
            }],
            "limitations": [],
            "next_action": "Review C:\\private\\settings.json.",
        },
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
    )

    public = to_public_run_status(run, event_sequence=1, provider_attributions=[])

    assert public.user_response is not None
    assert public.user_response.outcome == "failed"
    assert "private-value" not in public.user_response.summary
    assert "C:\\private" not in public.user_response.summary
    assert "private-value" not in " ".join(public.user_response.achievements)
    assert "C:\\private" not in (public.user_response.next_action or "")


def test_public_run_response_cannot_claim_success_for_a_failed_status():
    run = SimpleNamespace(
        id="run-1",
        session_id="session-1",
        status="failed",
        current_step="training",
        progress_percent=100,
        user_response_json={
            "outcome": "completed",
            "summary": "Training completed.",
            "achievements": ["Model training completed."],
            "results": [],
            "limitations": [],
            "next_action": None,
        },
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
    )

    public = to_public_run_status(run, event_sequence=1, provider_attributions=[])

    assert public.user_response.outcome == "failed"
    assert public.user_response.achievements == []
    assert public.user_response.results == []
    assert "completed successfully" not in public.user_response.summary.lower()


def test_public_chat_messages_hide_internal_tool_records_and_sanitize_assistant_text():
    rows = [
        SimpleNamespace(id="u", role="user", content="Analyze this dataset", tool_calls=None, tool_results=None, created_at=datetime.now(timezone.utc)),
        SimpleNamespace(id="internal", role="assistant", content="", tool_calls={"calls": [{"name": "train_models"}]}, tool_results=None, created_at=datetime.now(timezone.utc)),
        SimpleNamespace(id="tool", role="tool", content="raw result", tool_calls=None, tool_results={"result": "/srv/private/model.pkl"}, created_at=datetime.now(timezone.utc)),
        SimpleNamespace(id="a", role="assistant", content="Training completed. Saved to C:\\private\\model.pkl", tool_calls=None, tool_results=None, created_at=datetime.now(timezone.utc)),
    ]
    public = to_public_chat_messages(rows)

    assert [message.id for message in public] == ["u", "a"]
    assert all(not hasattr(message, "tool_calls") for message in public)
    assert "C:\\private" not in public[-1].content


def test_public_image_epoch_event_exposes_only_allowlisted_history():
    persisted = SimpleNamespace(
        id="event-2",
        run_id="run-1",
        sequence=4,
        event_type="image.epoch",
        step="image_training",
        progress_percent=50,
        message="Epoch 1/2: train_loss=0.5000",
        payload={
            "history": {
                "epoch": 0,
                "train_loss": 0.5,
                "train_accuracy": 0.75,
                "val_loss": None,
                "val_accuracy": "not-a-number",
                "learning_rate": 0.001,
                "backbone_frozen": True,
                "duration_seconds": 1.25,
                "is_best": False,
                "checkpoint_path": "/srv/private/model.pt",
            },
            "resources": {"rss_bytes": 123, "hostname": "private-host"},
        },
        created_at=datetime.now(timezone.utc),
    )

    public = to_public_run_event(persisted)

    assert public.event_type == "image.epoch"
    assert public.step == "training"
    assert public.payload == {
        "history": {
            "epoch": 0,
            "train_loss": 0.5,
            "train_accuracy": 0.75,
            "learning_rate": 0.001,
            "backbone_frozen": True,
            "duration_seconds": 1.25,
            "is_best": False,
        }
    }
