"""Build and sanitize the response shown to an Agent user."""
from __future__ import annotations

import re
import json
from typing import Any
from urllib.parse import parse_qsl, quote, urlsplit

from pydantic import ValidationError

from app.schemas.agent_response import AgentResultLink, AgentUserResponse, DimensionalityReductionAgentSummary

_STACK_TRACE = re.compile(
    r"(?im)(?:^Traceback \(most recent call last\):|^\s*File \"[^\"]+\", line \d+|^Stack trace:)"
)
_SECRET_VALUE = re.compile(
    r"(?i)[\"']?\b(?:api[_ -]?key|authorization|access[_ -]?token|refresh[_ -]?token|token|secret|password)\b[\"']?"
    r"\s*[:=]\s*(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;}\]]+)",
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[^\s,;]+")
_PROVIDER_TOKEN = re.compile(
    r"\b(?:sk|rk)-[A-Za-z0-9_-]{12,}\b|\bAIza[A-Za-z0-9_-]{20,}\b|"
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bhf_[A-Za-z0-9]{20,}\b"
)
_INTERNAL_FIELD = re.compile(
    r"(?i)[\"']?(?:tool_calls|tool_results|report_path|notebook_path|artifact_uri|"
    r"training_controls|preprocessing_config|function_call)[\"']?\s*:"
)
_WINDOWS_PATH = re.compile(r"(?i)\b[A-Z]:\\[^\r\n<>\"']*?(?=[\"']|[.!?;]\s|$)")
_UNIX_PATH = re.compile(
    r"(?<![:\w])/(?:[A-Za-z_.][^/\r\n<>\"']*/)+[^/\r\n<>\"']+?(?=[\"']|[.!?;]\s|$)"
    r"|(?<![\w:])/[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}\b"
)
_URL = re.compile(r"\bhttps?://[^\s<>\"]+", re.IGNORECASE)
_INTERNAL_TOOL = re.compile(
    r"\b(?:propose_plan|inspect_dataset|get_session_status|run_eda|run_preprocessing|"
    r"train_models|run_clustering|run_anomaly_detection|generate_report|rerun_pipeline|load_from_kaggle|set_target_column|"
    r"get_operations_log|apply_preprocessing|create_visualization|predict|"
    r"inspect_image_dataset|recommend_image_config|propose_image_training_plan|"
    r"start_image_training|get_image_training_status|explain_image_results|"
    r"list_image_models|image_prediction_help|generate_image_notebook|"
    r"profile_image_dataset|compare_image_runs|recommend_image_automl|"
    r"analyze_image_errors|image_resume_guidance|image_export_readiness)\b",
    re.IGNORECASE,
)
# Provider links the user legitimately needs (Colab/Kaggle notebooks)
# survive sanitization; every other URL is hidden (CR3-28).
_ALLOWED_URL_HOSTS = {
    "colab.research.google.com", "www.kaggle.com", "kaggle.com",
    "drive.google.com",
}

_TOOL_ACHIEVEMENTS = {
    "run_eda": "Exploratory analysis completed.",
    "run_preprocessing": "Data preprocessing completed.",
    "start_image_training": "Image training was queued from the approved plan.",
    "propose_image_training_plan": "An image training plan is ready for approval.",
    "inspect_image_dataset": "Image dataset inspection completed.",
    "explain_image_results": "Image results were explained from recorded metrics.",
    "generate_image_notebook": "A portable image notebook was generated locally.",
    "profile_image_dataset": "Image dataset profile completed.",
    "analyze_image_errors": "Image error analysis completed.",
}
_PROVIDER_FAILURES = {
    "provider_authentication_failed": "The selected AI provider could not authenticate the request. Check its saved setup and try again.",
    "provider_model_not_found": "The selected AI model is unavailable. Check the provider model setting and try again.",
    "provider_network_error": "The selected AI provider could not be reached. Check its connection settings and try again.",
    "provider_timeout": "The selected AI provider did not respond in time. Try again shortly.",
    "provider_rate_limited": "The selected AI provider is busy. Try again shortly.",
    "provider_server_error": "The selected AI provider is temporarily unavailable. Try again shortly.",
    "provider_unavailable": "The selected AI provider is unavailable. Check its setup and try again.",
    "provider_request_failed": "The selected AI provider could not complete the request. Check its setup and try again.",
}


def sanitize_agent_text(text: str | None) -> str:
    """Remove implementation details before returning assistant-authored text."""
    value = str(text or "").strip()
    if not value:
        return "The request is ready for another attempt."
    if _INTERNAL_FIELD.search(value):
        return "The Agent response is unavailable. Review the run status for confirmed outcomes."
    if value[:1] in "[{":
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            decoded = None
        if isinstance(decoded, (dict, list)):
            return "The Agent response is unavailable. Review the run status for confirmed outcomes."
    if _STACK_TRACE.search(value):
        return "The request could not be completed. Check the run details and try again."
    value = _BEARER_TOKEN.sub("[hidden]", value)
    value = _SECRET_VALUE.sub("[hidden]", value)
    value = _PROVIDER_TOKEN.sub("[hidden]", value)
    value = _WINDOWS_PATH.sub("[hidden location]", value)
    # Protect allowed provider URLs from path scrubbing, hide others.
    protected: list[str] = []

    def _url_replacement(match: re.Match) -> str:
        url = match.group(0).rstrip(".,);]")
        try:
            host = (urlsplit(url).hostname or "").casefold()
        except ValueError:
            host = ""
        if host in _ALLOWED_URL_HOSTS:
            protected.append(url)
            return f"\x00{len(protected) - 1}\x00"
        return "a configured service"

    value = _URL.sub(_url_replacement, value)
    value = _UNIX_PATH.sub("[hidden location]", value)
    for index, url in enumerate(protected):
        value = value.replace(f"\x00{index}\x00", url)
    value = _INTERNAL_TOOL.sub("analysis step", value)
    value = re.sub(r"\b(?:tool|function)\s+call\b", "analysis step", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:1997].rstrip() + "…" if len(value) > 2000 else value


def _confirmed(item: dict[str, Any]) -> bool:
    return item.get("success") is True and isinstance(item.get("result"), dict)


def _training_confirmed(tool_results: list[dict[str, Any]]) -> bool:
    for item in tool_results:
        if not _confirmed(item):
            continue
        name = item.get("name")
        result = item["result"]
        if name == "train_models" and isinstance(result.get("best_model"), str):
            return True
        if name in {"propose_plan", "rerun_pipeline"} and (
            result.get("analysis_status") == "success"
            or isinstance(result.get("best_model"), str)
        ):
            return True
    return False


def _clustering_confirmed(tool_results: list[dict[str, Any]]) -> bool:
    return any(
        _confirmed(item)
        and item.get("name") == "run_clustering"
        and item["result"].get("task_type") == "clustering"
        and isinstance(item["result"].get("estimator_id"), str)
        for item in tool_results
    )


def _anomaly_detection_confirmed(tool_results: list[dict[str, Any]]) -> bool:
    return any(
        _confirmed(item)
        and item.get("name") == "run_anomaly_detection"
        and item["result"].get("task_type") == "anomaly_detection"
        and isinstance(item["result"].get("estimator_id"), str)
        for item in tool_results
    )


def _report_requested(tool_results: list[dict[str, Any]]) -> bool:
    for item in tool_results:
        if item.get("name") not in {"generate_report", "propose_plan", "rerun_pipeline"}:
            continue
        result = item.get("result")
        candidates = [result] if isinstance(result, dict) else []
        if isinstance(result, dict):
            candidates.extend(
                value for key in ("report", "report_result")
                if isinstance((value := result.get(key)), dict)
            )
        if any(
            candidate.get("report_status") is not None
            or candidate.get("status") in {"success", "html_only", "failed", "partial_success"}
            for candidate in candidates
        ) or item.get("name") == "generate_report" and item.get("attempted") is not False:
            return True
    return False


def _report_registered(tool_results: list[dict[str, Any]]) -> bool:
    for item in tool_results:
        if not _confirmed(item) or item.get("name") not in {"generate_report", "propose_plan", "rerun_pipeline"}:
            continue
        result = item["result"]
        candidates = [result]
        candidates.extend(
            value for key in ("report", "report_result")
            if isinstance((value := result.get(key)), dict)
        )
        if any(
            candidate.get("status") in {"success", "html_only"}
            and candidate.get("artifact_registered") is True
            for candidate in candidates
        ):
            return True
    return False


def _report_has_partial_artifact_failure(tool_results: list[dict[str, Any]]) -> bool:
    for item in tool_results:
        if not _confirmed(item) or item.get("name") not in {"generate_report", "propose_plan", "rerun_pipeline"}:
            continue
        result = item["result"]
        candidates = [result]
        candidates.extend(
            value for key in ("report", "report_result")
            if isinstance((value := result.get(key)), dict)
        )
        if any(
            candidate.get("status") == "html_only"
            or candidate.get("pdf_status") in {"failed", "error"}
            for candidate in candidates
        ):
            return True
    return False


def _has_failed_operation(tool_results: list[dict[str, Any]]) -> bool:
    return any(
        item.get("success") is False
        and not (
            item.get("attempted") is False
            and isinstance(item.get("result"), dict)
            and item["result"].get("error_type") == "PrerequisiteRequired"
        )
        for item in tool_results
    )


def _failure_summary(code: str | None, tool_results: list[dict[str, Any]]) -> str:
    if code in _PROVIDER_FAILURES:
        return _PROVIDER_FAILURES[code]
    if code == "token_budget_exceeded":
        return (
            "The Agent stopped because it reached its per-turn token "
            "budget. Confirmed results remain available; start a new "
            "request to continue."
        )
    if code == "operation_not_confirmed":
        return "The analysis did not start because no requested work was confirmed. Try again or adjust the request."
    if any(item.get("name") == "train_models" and item.get("success") is False for item in tool_results):
        return "Model training could not be completed. Review the run details and try again."
    if any(item.get("name") == "run_clustering" and item.get("success") is False for item in tool_results):
        return "Clustering could not be completed. Review the validated feature and resource limits, then try again."
    if any(item.get("name") == "run_anomaly_detection" and item.get("success") is False for item in tool_results):
        return "Anomaly detection could not be completed. Review the feature selection and resource limits, then try again."
    if code in {"dataset_unavailable", "session_not_found", "dataset_archived"}:
        return "This dataset is unavailable for analysis. Choose an active dataset and try again."
    if code in {"ownership_error", "permission_denied"}:
        return "This run is not available for the current account. Open a run that belongs to you."
    if code in {"invalid_configuration", "configuration_missing"}:
        return "The saved analysis settings are incomplete. Review the settings and start a new analysis."
    if _report_requested(tool_results) and not _report_registered(tool_results):
        return "The report could not be generated. Review the available analysis results and try again."
    return "The requested analysis could not be completed. Review the run details and try again."


def build_agent_user_response(
    *,
    run_status: str,
    tool_results: list[dict[str, Any]],
    session_id: str,
    run_id: str,
    failure_code: str | None = None,
    natural_language: str | None = None,
) -> AgentUserResponse:
    """Create a deterministic response from confirmed backend tool outcomes."""
    results: list[AgentResultLink] = []
    achievements: list[str] = []
    limitations: list[str] = []
    training_ready = _training_confirmed(tool_results)
    clustering_ready = _clustering_confirmed(tool_results)
    anomaly_ready = _anomaly_detection_confirmed(tool_results)
    dr_summary = None
    composition = None
    from app.schemas.agent_response import CompositionAgentSummary

    for item in tool_results:
        if not _confirmed(item) or item.get("name") != "run_composition":
            continue
        result = item["result"]
        if result.get("run_id") != run_id or result.get("session_id") != session_id or result.get("status") != "completed":
            continue
        try:
            composition = CompositionAgentSummary.model_validate({
                key: result[key] for key in CompositionAgentSummary.model_fields if key in result
            })
        except (TypeError, ValueError):
            continue
        break
    for item in tool_results:
        if not _confirmed(item) or item.get("name") != "run_dimensionality_reduction":
            continue
        result = item["result"]
        if result.get("task_type") != "dimensionality_reduction" or result.get("run_id") != run_id or not run_id:
            continue
        fields = DimensionalityReductionAgentSummary.model_fields
        try:
            dr_summary = DimensionalityReductionAgentSummary.model_validate({
                **{key: result[key] for key in fields if key in result},
                "session_id": session_id,
                "status": {"completed": "succeeded", "partial_success": "partially_completed"}.get(run_status, run_status),
            })
        except (TypeError, ValueError):
            continue
        break
    report_requested = _report_requested(tool_results)
    report_ready = _report_registered(tool_results)

    if training_ready:
        achievements.append("Model training completed.")
        for item in tool_results:
            if not _confirmed(item):
                continue
            execution = item["result"].get("feature_selection_execution")
            if not isinstance(execution, dict):
                continue
            outcome = execution.get("outcome")
            effective = execution.get("effective") or {}
            policy = execution.get("policy") or {}
            method = effective.get("method")
            rule = policy.get("policy_rule_id")
            version = policy.get("policy_version")
            if outcome == "selector_applied" and isinstance(method, str):
                achievements.append(
                    "Automatic feature selection applied "
                    f"{method.replace('_', ' ')}"
                    + (f" (policy {rule}, version {version})" if rule else "")
                    + "."
                )
            elif outcome == "opted_out":
                achievements.append(
                    "Automatic feature selection was turned off at your request; "
                    "all features were kept."
                )
            elif outcome == "baseline_better_than_selector":
                achievements.append(
                    "Automatic feature selection was compared with the "
                    "no-selector baseline on the same cross-validation "
                    "folds; the baseline scored better and was kept."
                )
            elif outcome == "baseline_after_selection_failures":
                limitations.append(
                    "Automatic feature selection could not complete safely, "
                    "so the baseline pipeline without a selector was used."
                )
            break
    if clustering_ready:
        achievements.append("Clustering completed on the fitted dataset.")
    if anomaly_ready:
        achievements.append("Anomaly detection completed on the fitted dataset.")
    if composition:
        achievements.append(f"Reduction and clustering completed with {composition.dr_estimator_id} and {composition.clustering_estimator_id}.")
        results.append(AgentResultLink(
            label="View composite results and visualization",
            href=f"/workspace/results?session_id={quote(session_id, safe='')}&run_id={quote(run_id, safe='')}",
        ))
    if dr_summary:
        achievements.append(
            f"Dimensionality reduction completed with {dr_summary.estimator_name} on "
            f"{dr_summary.fitted_row_count:,} rows and {dr_summary.output_component_count:,} components."
        )
        results.append(AgentResultLink(
            label="View dimensionality reduction results",
            href=f"/workspace/results?session_id={quote(session_id, safe='')}&run_id={quote(run_id, safe='')}",
        ))
    if training_ready and session_id and run_id:
        results.append(AgentResultLink(
            label="View results",
            href=(
                f"/workspace/results?session_id={quote(session_id, safe='')}&"
                f"run_id={quote(run_id, safe='')}"
            ),
        ))
    if clustering_ready and session_id and run_id:
        results.append(AgentResultLink(
            label="View clustering results",
            href=(
                f"/workspace/results?session_id={quote(session_id, safe='')}&"
                f"run_id={quote(run_id, safe='')}"
            ),
        ))
    if anomaly_ready and session_id and run_id:
        results.append(AgentResultLink(
            label="View anomaly detection results",
            href=(
                f"/workspace/results?session_id={quote(session_id, safe='')}&"
                f"run_id={quote(run_id, safe='')}"
            ),
        ))
    for item in tool_results:
        if not _confirmed(item):
            continue
        achievement = _TOOL_ACHIEVEMENTS.get(str(item.get("name")))
        if achievement and achievement not in achievements:
            achievements.append(achievement)
        if item.get("name") == "recommend_feature_selection":
            recommendation_id = item["result"].get("recommendation_id")
            if (
                isinstance(recommendation_id, str)
                and item["result"].get("lifecycle_status") == "pending"
            ):
                achievements.append(
                    f"Feature Selection recommendation {recommendation_id} is pending approval."
                )
    for item in tool_results:
        if not _confirmed(item):
            continue
        if item.get("name") == "start_image_training" and item["result"].get(
            "status") == "queued":
            training_run_id = item["result"].get("training_run_id")
            if training_run_id and session_id:
                results.append(AgentResultLink(
                    label="View image training run",
                    href=(
                        f"/workspace/results?session_id={quote(session_id, safe='')}&"
                        f"run_id={quote(str(training_run_id), safe='')}"
                    ),
                ))
    if report_ready:
        results.append(AgentResultLink(
            label="View report",
            href=(
                f"/workspace/reports?session_id={quote(session_id, safe='')}&"
                f"run_id={quote(run_id, safe='')}"
            ),
        ))
    partial_report = _report_has_partial_artifact_failure(tool_results)
    report_failed = (report_requested and not report_ready) or partial_report
    if report_failed:
        if report_ready and partial_report:
            limitations.append("The report is available in HTML, but its PDF export could not be generated.")
        else:
            limitations.append(
                "The report could not be generated. Training results remain available."
                if training_ready
                else "The report could not be generated."
            )
    if _has_failed_operation(tool_results) and not report_failed:
        limitations.append("Some requested work could not be completed.")

    status = run_status.casefold()
    if status in {"awaiting_input", "needs_input"}:
        outcome = "awaiting_input"
        clarification = sanitize_agent_text(natural_language)
        summary = (
            clarification
            if natural_language and clarification != "The request is ready for another attempt."
            else "More information is needed before the analysis can continue."
        )
        next_action = "Provide the requested details to continue."
    elif status == "awaiting_approval":
        outcome = "awaiting_approval"
        summary = "The analysis plan is waiting for your approval."
        next_action = "Review and approve the plan to continue."
    elif status == "cancelled":
        outcome = "cancelled"
        summary = "The run was cancelled. Completed results remain available." if achievements else "The run was cancelled before it finished."
        next_action = "Start another run when you are ready." if not results else "Review any completed results."
    elif status in {"failed", "incomplete"} and not achievements:
        outcome = "failed"
        summary = _failure_summary(failure_code, tool_results)
        next_action = "Check the saved settings and try again."
    elif status in {"partial", "partial_success", "partially_completed"} or report_failed or (
        _has_failed_operation(tool_results) and bool(achievements)
    ):
        outcome = "partial"
        summary = (
            "Analysis completed, but one or more requested outputs were unavailable."
            if training_ready
            else "Some requested work completed, but the request remains incomplete."
        )
        next_action = "Review the available results and retry the missing output if needed." if results else "Review the run details and try again."
    elif status in {"failed", "incomplete"}:
        outcome = "failed"
        summary = _failure_summary(failure_code, tool_results)
        next_action = "Check the saved settings and try again."
    elif achievements or results:
        outcome = "completed"
        summary = "Analysis completed successfully."
        next_action = "Review the available results." if results else None
    else:
        outcome = "answered"
        summary = sanitize_agent_text(natural_language)
        next_action = None

    if status in {"failed", "incomplete"} and achievements:
        outcome = "partial"
        summary = "Some requested work completed, but the request remains incomplete."
        next_action = "Review the available results and try again." if results else "Review the run details and try again."
    if failure_code == "token_budget_exceeded":
        # ML-13: the budget stop must be visible, not a generic partial.
        limitations.append(_failure_summary(failure_code, tool_results))
        if outcome in {"partial", "failed"}:
            summary = _failure_summary(failure_code, tool_results)
            next_action = "Start a new request to continue."

    return AgentUserResponse(
        outcome=outcome,
        summary=summary,
        achievements=achievements,
        results=results,
        limitations=limitations,
        next_action=next_action,
        dimensionality_reduction=dr_summary,
        composition=composition,
    )


def build_cancelled_agent_user_response(
    *,
    previous_response: Any,
    session_id: str,
    run_id: str,
) -> AgentUserResponse:
    """Keep confirmed waiting-run facts when cancellation stops further work."""
    achievements: list[str] = []
    results: list[AgentResultLink] = []
    limitations: list[str] = []
    try:
        previous = AgentUserResponse.model_validate(previous_response)
    except (ValidationError, TypeError):
        previous = None

    if previous and previous.outcome in {"awaiting_input", "awaiting_approval"}:
        achievements = [sanitize_agent_text(item) for item in previous.achievements]
        limitations = [sanitize_agent_text(item) for item in previous.limitations]
        for result in previous.results:
            query = parse_qsl(urlsplit(result.href).query, keep_blank_values=True)
            if len(query) != 2 or dict(query) != {"session_id": session_id, "run_id": run_id}:
                continue
            label = sanitize_agent_text(result.label)[:80] or "View result"
            results.append(AgentResultLink(label=label, href=result.href))

    has_completed_work = bool(achievements or results)
    return AgentUserResponse(
        outcome="cancelled",
        summary=(
            "The run was cancelled. Completed results remain available."
            if has_completed_work
            else "The run was cancelled before it finished."
        ),
        achievements=achievements,
        results=results,
        limitations=limitations,
        next_action=(
            "Review any completed results."
            if results
            else "Start another run when you are ready."
        ),
    )
