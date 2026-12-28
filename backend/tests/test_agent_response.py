from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.agent_response import AgentUserResponse
from app.services.agent_response import build_agent_user_response, sanitize_agent_text


def test_success_response_links_only_confirmed_training_results():
    session_id = "11111111-1111-1111-1111-111111111111"
    run_id = "22222222-2222-2222-2222-222222222222"
    response = build_agent_user_response(
        run_status="completed",
        tool_results=[
            {"name": "train_models", "success": True, "result": {"best_model": "RandomForest"}},
            {"name": "generate_report", "success": False, "result": {"status": "failed", "artifact_registered": False}},
        ],
        session_id=session_id,
        run_id=run_id,
    )

    assert response.outcome == "partial"
    assert response.achievements == ["Model training completed."]
    assert [item.model_dump() for item in response.results] == [
        {"label": "View results", "href": f"/workspace/results?session_id={session_id}&run_id={run_id}"}
    ]
    assert response.limitations == ["The report could not be generated. Training results remain available."]
    assert "report" not in " ".join(result.label for result in response.results).lower()


def test_pending_feature_selection_response_includes_durable_id_and_approval_state():
    recommendation_id = "4d8faeba-4ae8-4d11-9c4d-02006f1e5014"
    response = build_agent_user_response(
        run_status="completed",
        tool_results=[
            {
                "name": "recommend_feature_selection",
                "success": True,
                "result": {
                    "recommendation_id": recommendation_id,
                    "lifecycle_status": "pending",
                    "proposal_status": "proposal_only",
                    "execution_status": "not_executed",
                },
            }
        ],
        session_id="session-id",
        run_id="run-id",
    )

    assert response.outcome == "completed"
    assert len(response.achievements) == 1
    assert recommendation_id in response.achievements[0]
    assert "pending approval" in response.achievements[0]


def test_failed_outcome_has_no_success_claim_or_result_link():
    response = build_agent_user_response(
        run_status="failed",
        tool_results=[{"name": "train_models", "success": False, "result": {"error": "private detail"}}],
        session_id="session-1",
        run_id="run-1",
        failure_code="provider_authentication_failed",
    )

    assert response.outcome == "failed"
    assert response.achievements == []
    assert response.results == []
    assert "authenticate" in response.summary.lower()
    assert "private detail" not in response.summary


def test_anomaly_completion_links_dedicated_results_and_report_pages():
    session_id = "11111111-1111-1111-1111-111111111111"
    run_id = "22222222-2222-2222-2222-222222222222"
    response = build_agent_user_response(
        run_status="completed",
        tool_results=[
            {"name": "run_anomaly_detection", "success": True, "result": {"task_type": "anomaly_detection", "estimator_id": "anomaly_detection.isolation_forest", "anomaly_summary": {"detected_anomaly_count": 3}}},
            {"name": "generate_report", "success": True, "result": {"status": "success", "artifact_registered": True}},
        ],
        session_id=session_id,
        run_id=run_id,
    )
    assert [result.label for result in response.results] == ["View anomaly detection results", "View report"]
    assert response.results[0].href == f"/workspace/results?session_id={session_id}&run_id={run_id}"


def test_report_link_requires_backend_registered_artifact():
    response = build_agent_user_response(
        run_status="completed",
        tool_results=[{"name": "generate_report", "success": True, "result": {"status": "success", "artifact_registered": False}}],
        session_id="session-1",
        run_id="run-1",
    )

    assert response.results == []


def test_successful_rerun_pipeline_links_its_nested_registered_report():
    response = build_agent_user_response(
        run_status="completed",
        tool_results=[{
            "name": "rerun_pipeline",
            "success": True,
            "result": {
                "status": "success",
                "analysis_status": "success",
                "best_model": "RandomForest",
                "report_status": "success",
                "report": {"status": "success", "artifact_registered": True},
            },
        }],
        session_id="11111111-1111-1111-1111-111111111111",
        run_id="22222222-2222-2222-2222-222222222222",
    )

    assert response.outcome == "completed"
    assert [result.label for result in response.results] == ["View results", "View report"]
    assert response.limitations == []


def test_rerun_pipeline_uses_nested_registered_report_and_preserves_partial_pdf_failure():
    session_id = "11111111-1111-1111-1111-111111111111"
    run_id = "22222222-2222-2222-2222-222222222222"
    response = build_agent_user_response(
        run_status="completed",
        tool_results=[{
            "name": "rerun_pipeline",
            "success": True,
            "result": {
                "status": "partial_success",
                "analysis_status": "success",
                "best_model": "RandomForest",
                "report_status": "html_only",
                "pdf_status": "failed",
                "report": {
                    "status": "html_only",
                    "artifact_registered": True,
                    "pdf_status": "failed",
                },
            },
        }],
        session_id=session_id,
        run_id=run_id,
    )

    assert response.outcome == "partial"
    assert response.achievements == ["Model training completed."]
    assert [result.label for result in response.results] == ["View results", "View report"]
    assert "HTML" in response.limitations[0]
    assert "PDF" in response.limitations[0]


def test_awaiting_input_response_keeps_safe_target_clarification_details():
    response = build_agent_user_response(
        run_status="awaiting_input",
        tool_results=[],
        session_id="session-1",
        run_id="run-1",
        natural_language="Choose a target column. Candidate columns: churn, C:\\private\\file.csv.",
    )

    assert response.outcome == "awaiting_input"
    assert "Candidate columns: churn" in response.summary
    assert "C:\\private" not in response.summary
    assert response.next_action == "Provide the requested details to continue."


def test_waiting_and_cancelled_responses_use_their_own_outcomes():
    waiting = build_agent_user_response(
        run_status="awaiting_input", tool_results=[], session_id="s", run_id="r"
    )
    cancelled = build_agent_user_response(
        run_status="cancelled", tool_results=[], session_id="s", run_id="r"
    )

    assert waiting.outcome == "awaiting_input"
    assert waiting.next_action
    assert cancelled.outcome == "cancelled"
    assert "cancel" in cancelled.summary.lower()


def test_agent_user_response_rejects_unknown_outcomes():
    with pytest.raises(ValidationError):
        AgentUserResponse(outcome="running", summary="In progress")


def test_agent_result_link_rejects_external_or_credential_bearing_links():
    with pytest.raises(ValidationError):
        AgentUserResponse.model_validate({
            "outcome": "completed",
            "summary": "Completed.",
            "results": [{"label": "Open", "href": "https://example.test/"}],
        })
    with pytest.raises(ValidationError):
        AgentUserResponse.model_validate({
            "outcome": "completed",
            "summary": "Completed.",
            "results": [{
                "label": "Open",
                "href": "/workspace/results?session_id=11111111-1111-1111-1111-111111111111&run_id=22222222-2222-2222-2222-222222222222&token=private",
            }],
        })


def test_safe_agent_text_removes_paths_secrets_stack_traces_and_tool_names():
    sanitized = sanitize_agent_text(
        "Traceback (most recent call last):\n File \"C:\\private\\worker.py\"\n"
        "train_models failed with api_key=top-secret at /srv/app/private.csv; "
        "Bearer live-token and sk-proj-12345678901234567890"
    )

    assert "Traceback" not in sanitized
    assert "C:\\private" not in sanitized
    assert "/srv/app" not in sanitized
    assert "top-secret" not in sanitized
    assert "api_key" not in sanitized
    assert "train_models" not in sanitized


def test_safe_agent_text_removes_windows_and_unix_paths_that_contain_spaces():
    sanitized = sanitize_agent_text(
        "Windows path: C:\\Program Files\\Melyron\\private model.pkl. "
        "Unix path: /srv/shared project/private model.pkl. Please retry."
    )

    assert "Program Files" not in sanitized
    assert "private model.pkl" not in sanitized
    assert "/srv/shared" not in sanitized
    assert "Please retry." in sanitized


def test_safe_agent_text_removes_a_root_level_unix_file_path():
    sanitized = sanitize_agent_text("The artifact is at /private-model.pkl. Review the run.")

    assert "/private-model.pkl" not in sanitized
    assert "Review the run." in sanitized


def test_legacy_assistant_tool_dump_is_not_returned_as_a_user_message():
    sanitized = sanitize_agent_text(
        '[{"tool":"train_models","report_path":"/srv/private/report.pdf",'
        '"training_controls":{"api_key":"secret"}}]'
    )

    assert "report_path" not in sanitized
    assert "training_controls" not in sanitized
    assert "/srv/private" not in sanitized


def test_safe_agent_text_redacts_bearer_and_provider_token_shapes():
    sanitized = sanitize_agent_text(
        "Authorization: Bearer live-token-value sk-proj-12345678901234567890"
    )

    assert "live-token-value" not in sanitized
    assert "sk-proj-12345678901234567890" not in sanitized


def test_safe_agent_text_redacts_quoted_secrets_in_prose_and_fenced_json():
    inline = sanitize_agent_text(
        'Configuration dump: {"api_key": "private-value", "refresh_token": "another-private-value"}'
    )
    fenced = sanitize_agent_text(
        '```json\n{"password": "private-password"}\n```'
    )

    assert "private-value" not in inline
    assert "another-private-value" not in inline
    assert "private-password" not in fenced
