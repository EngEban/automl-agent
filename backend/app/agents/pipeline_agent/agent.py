"""Controlled Pipeline Agent lifecycle: plan, execute, observe, and respond."""
from __future__ import annotations

import asyncio
import hashlib
import json
import inspect
import logging
import re
from typing import Any

from sqlalchemy.orm import Session as DBSession
from starlette.concurrency import run_in_threadpool

from app.agents.pipeline_agent import executor
from app.agents.pipeline_agent.llm import (
    AgentConfigurationError,
    MalformedAgentResponse,
    chat,
    estimate_token_count,
    extract_message,
    extract_usage,
)
from app.agents.pipeline_agent.memory import (
    _strip_raw_rows,
    format_tool_result,
    load_history,
)
from app.agents.pipeline_agent.planning import RequestPlan, prepare_request_plan
from app.agents.pipeline_agent.prompts import build_system_prompt
from app.agents.pipeline_agent.tools import (
    ToolValidationError,
    UnknownToolError,
    get_tool_schemas,
    validate_tool_arguments,
)
from app.config.settings import settings
from app.schemas.chat import AnalysisOptions
from app.db.crud import create_message, get_latest_plan_for_run, get_run, get_session
from app.db.session import SessionLocal
from app.services.run_service import emit_event, is_cancellation_requested
from app.services.provider_runtime import RuntimeProvider
from app.services.agent_response import build_agent_user_response

logger = logging.getLogger(__name__)
execute_tool = executor.execute_tool
_EXPENSIVE_TOOLS = frozenset({
    "train_models", "run_clustering", "run_anomaly_detection", "run_dimensionality_reduction", "run_composition",
    "rerun_pipeline", "generate_report", "load_from_kaggle",
    "start_image_training",
})

# ML-23: attempted expensive calls are recorded process-wide by
# session while their worker thread may still be running.  A tool
# timeout frees the agent but cannot kill the thread, so without this
# record a retry (same turn or a later one) duplicates the expensive
# work and races the still-running original on session state.  The
# entry is dropped by the future's done callback; a retry is only
# allowed once no expensive call for the session is in flight.
_INFLIGHT_EXPENSIVE: dict[tuple[str, str], Any] = {}


def _record_inflight_expensive(session_id: str, tool_name: str, future: Any) -> None:
    if tool_name not in _EXPENSIVE_TOOLS:
        return
    if not hasattr(future, "add_done_callback") or not hasattr(future, "done"):
        # Not a trackable future (e.g. a bare coroutine in tests);
        # there is no background thread to guard against.
        return
    key = (str(session_id), tool_name)
    _INFLIGHT_EXPENSIVE[key] = future

    def _clear(done: Any, _key: tuple[str, str] = key) -> None:
        if _INFLIGHT_EXPENSIVE.get(_key) is done:
            _INFLIGHT_EXPENSIVE.pop(_key, None)

    future.add_done_callback(_clear)


def _inflight_expensive_tool(session_id: str) -> str | None:
    """Name of an expensive tool still running for this session, if any.

    Finished entries are pruned here too, so a completed background
    operation never blocks a legitimate retry.
    """
    for (owner, tool_name), future in list(_INFLIGHT_EXPENSIVE.items()):
        if owner != str(session_id):
            continue
        if future.done():
            _INFLIGHT_EXPENSIVE.pop((owner, tool_name), None)
            continue
        return tool_name
    return None


class _PrerequisiteRequired(ToolValidationError):
    """A required low-cost planning step has not completed in this turn."""


def _execute_tool_in_fresh_session(
    session_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    run_id: str | None,
    user_id: str | None,
    report_mode: str = "standard",
) -> dict[str, Any]:
    """Keep SQLAlchemy sessions thread-confined for synchronous tool calls."""
    tool_db = SessionLocal()
    try:
        if run_id is None and user_id is None:
            return execute_tool(
                session_id, tool_name, arguments, tool_db, report_mode=report_mode
            )
        context = {"run_id": run_id, "user_id": user_id, "report_mode": report_mode}
        return execute_tool(
            session_id, tool_name, arguments, tool_db, **context
        )
    finally:
        tool_db.close()


def _parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    """Decode a structured dictionary or serialized JSON object."""
    if raw_arguments is None or raw_arguments == "":
        return {}
    arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    if not isinstance(arguments, dict):
        raise ToolValidationError("Tool arguments must be a JSON object.")
    return arguments


def _error_result(tool_name: str, error: str, error_type: str) -> dict[str, Any]:
    return {"ok": False, "tool": tool_name, "error": error, "error_type": error_type}


def _close_db_if_open(db: DBSession) -> None:
    close = getattr(db, "close", None)
    if callable(close):
        close()


def _run_progress(db: DBSession, run_id: str) -> int:
    run = get_run(db, run_id)
    return int(getattr(run, "progress_percent", 0) or 0)


def _call_fingerprint(tool_name: str, arguments: dict[str, Any]) -> str:
    encoded = json.dumps(
        {"tool": tool_name, "arguments": arguments},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_mode_options(mode: str, analysis_options: dict[str, Any] | None) -> dict[str, Any]:
    if mode not in {"simple", "advanced"}:
        raise ValueError("Mode must be 'simple' or 'advanced'.")

    if analysis_options is None:
        return {}

    if not isinstance(analysis_options, dict):
        raise ValueError("Analysis options must be an object.")

    # Empty options are valid in both modes.
    if not analysis_options:
        return {}

    if mode != "advanced":
        # Simple mode accepts exactly one option: opting out of the
        # automatic feature selector. It only ever removes work.
        if set(analysis_options) != {"feature_selection_opt_out"}:
            raise ValueError("Analysis options are available only in Advanced Mode.")
        if not isinstance(analysis_options["feature_selection_opt_out"], bool):
            raise ValueError("feature_selection_opt_out must be a boolean.")
        return {"feature_selection_opt_out": analysis_options["feature_selection_opt_out"]}
    supported = set(AnalysisOptions.model_fields)
    unsupported = set(analysis_options) - supported
    if unsupported:
        raise ValueError(
            "Unsupported advanced option(s): " + ", ".join(sorted(unsupported)) + "."
        )
    target = analysis_options.get("target_column")
    task_type = analysis_options.get("task_type")
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise ValueError("Advanced target_column must be a non-empty string.")
    if task_type is not None and task_type not in {"classification", "regression"}:
        raise ValueError("Advanced task_type must be classification or regression.")
    normalized = {
        key: value.strip() if isinstance(value, str) else value
        for key, value in analysis_options.items()
    }
    try:
        return AnalysisOptions.model_validate(normalized).model_dump(exclude_none=True)
    except Exception as exc:
        raise ValueError(f"Invalid advanced analysis options: {exc}") from exc


_STRUCTURED_TRAINING_OPTIONS = (
    "model_selection",
    "cv_folds",
    "cv_scoring",
    "tuning_enabled",
    "tuning_trials",
    "split_strategy",
    "group_column",
    "time_column",
    "random_state",
)


_KAGGLE_REF_RE = re.compile(
    r"(?:kaggle\.com/datasets/)?([A-Za-z0-9][A-Za-z0-9_-]*)/"
    r"([A-Za-z0-9][A-Za-z0-9_-]*)"
)


def _apply_trusted_options(
    tool_name: str,
    arguments: dict[str, Any],
    options: dict[str, Any],
    plan: RequestPlan,
    user_message: str = "",
) -> dict[str, Any]:
    result = dict(arguments)
    # M9: Kaggle/anomaly arguments are not trusted-bound by the
    # training-options path above; bind them to the user's own
    # message or require clarification instead of executing a
    # model-chosen dataset / evaluation-label mapping.
    if tool_name == "load_from_kaggle":
        refs = {
            f"{owner}/{name}"
            for owner, name in _KAGGLE_REF_RE.findall(user_message or "")
        }
        if len(refs) != 1:
            raise ToolValidationError(
                "Which Kaggle dataset should I load? Please give "
                "exactly one reference in owner/dataset-name format "
                "in your message."
            )
        result["kaggle_ref"] = refs.pop()
        return result
    if tool_name == "run_anomaly_detection":
        message = user_message or ""
        evaluation_column = result.get("evaluation_target_column")
        if evaluation_column and str(evaluation_column) not in message:
            raise ToolValidationError(
                "Which column holds the evaluation labels? Please "
                "name it exactly in your message; I will not guess "
                "the evaluation label column."
            )
        if "anomaly_label_value" in result:
            value = result["anomaly_label_value"]
            if str(value) not in message:
                raise ToolValidationError(
                    "Which value in the evaluation label column "
                    "means anomaly? Please state it exactly in your "
                    "message; I will not guess the label mapping."
                )
            if not evaluation_column:
                raise ToolValidationError(
                    "Which column holds the evaluation labels? "
                    "Please name it exactly in your message."
                )
        # Model-chosen hyperparameters/selector are not user-bound;
        # catalog defaults apply unless a trusted options path sets them.
        result.pop("estimator_parameters", None)
        result.pop("feature_selection", None)
        return result
    execution_tools = {"train_models", "rerun_pipeline", "run_preprocessing"}
    if tool_name in execution_tools:
        if plan.target_column:
            result["target_column"] = plan.target_column
        else:
            # Do not let the model resolve an ambiguous target by guessing.
            result.pop("target_column", None)
        if options.get("task_type"):
            result["task_type"] = options["task_type"]
        # A recommendation reference is trusted only from the user's
        # Advanced options, never from model-proposed tool arguments.
        result.pop("feature_selection_recommendation_id", None)
        if plan.feature_selection_opt_out or options.get("feature_selection_opt_out") is True:
            # The user's refusal wins over any model-proposed selector.
            result.pop("feature_selection", None)
            result["feature_selection_opt_out"] = True
        elif options.get("feature_selection_recommendation_id") is not None:
            # The owner explicitly approved this stored recommendation; the
            # executor reserves it and uses only the stored configuration.
            if tool_name == "train_models":
                result["feature_selection_recommendation_id"] = options[
                    "feature_selection_recommendation_id"
                ]
            result.pop("feature_selection", None)
            result.pop("feature_selection_opt_out", None)
        elif options.get("feature_selection") is not None:
            result["feature_selection"] = options["feature_selection"]
            result.pop("feature_selection_opt_out", None)
        else:
            result.pop("feature_selection", None)
            result.pop("feature_selection_opt_out", None)
        if options.get("preprocessing") is not None:
            result["preprocessing"] = options["preprocessing"]
        else:
            result.pop("preprocessing", None)
        for key in _STRUCTURED_TRAINING_OPTIONS:
            if tool_name != "run_preprocessing" and options.get(key) is not None:
                result[key] = options[key]
            elif tool_name != "run_preprocessing":
                result.pop(key, None)
    elif tool_name == "set_target_column" and options.get("target_column"):
        # An explicit target named in the current message takes precedence.
        result.setdefault("column", options["target_column"])
    elif tool_name == "propose_plan":
        if plan.target_column:
            result["target_column"] = plan.target_column
        result["task_type"] = options.get("task_type") or "auto"
        if options.get("feature_selection") is not None:
            result["feature_selection"] = options["feature_selection"]
        else:
            result.pop("feature_selection", None)
        if options.get("preprocessing") is not None:
            result["preprocessing"] = options["preprocessing"]
        else:
            result.pop("preprocessing", None)
        for key in _STRUCTURED_TRAINING_OPTIONS:
            if options.get(key) is not None:
                result[key] = options[key]
            else:
                result.pop(key, None)
    return result


def _tool_success(result: dict[str, Any]) -> bool:
    if result.get("ok") is not True:
        return False
    if result.get("status") == "partial_success":
        return result.get("analysis_status") == "success"
    return result.get("status") not in {"failed", "error", "needs_input"}


def _confirmed_result_summary(results: list[dict[str, Any]]) -> str:
    summaries = []
    for item in results:
        payload = item.get("result", {})
        summary = {"tool": item.get("name"), "status": payload.get("status", "success")}
        for key in (
            "target", "target_column", "task_type", "best_model", "best_score",
            "metric", "results", "evaluation", "final_test_metrics",
            "anomaly_summary", "estimator_id", "dimensionality_reduction_summary",
            "report_status", "pdf_status", "report_name",
            "notebook_artifact_id", "notebook_name", "training_controls",
            "preprocessing_config", "feature_selection_execution",
            "modality", "architecture", "training_run_id", "plan_id",
            "accuracy", "macro_f1", "total_images", "class_count",
        ):
            if key in payload and payload[key] is not None:
                summary[key] = payload[key]
        summaries.append(summary)
    # This text is shown to the user and replayed to the provider as
    # history; strip any nested *_path keys/path-like values (ML-2).
    return json.dumps(
        _strip_raw_rows(summaries), ensure_ascii=False,
        separators=(",", ":"), default=str,
    )[:5000]


def _clarification(result: dict[str, Any]) -> str:
    error = str(result.get("error") or "The target column needs confirmation.")
    candidates = result.get("target_candidates") or []
    if candidates:
        return error + " Candidate columns: " + ", ".join(map(str, candidates)) + "."
    return error


def _safe_failure(tool_name: str, result: dict[str, Any], prior: list[dict[str, Any]]) -> str:
    message = str(result.get("error") or "The operation did not complete.")
    succeeded = [item.get("name", "operation") for item in prior if item.get("success")]
    prefix = (
        f"The {tool_name} operation did not complete."
        if tool_name
        else "The requested operation did not complete."
    )
    if succeeded:
        prefix += " Earlier confirmed steps completed: " + ", ".join(succeeded) + "."
    return f"{prefix} {message}"


async def run_agent(
    session_id: str,
    user_message: str,
    db: DBSession,
    run_id: str | None = None,
    mode: str = "simple",
    analysis_options: dict[str, Any] | None = None,
    report_mode: str = "standard",
    user_id: str | None = None,
    provider: RuntimeProvider | None = None,
    user_message_persisted: bool = False,
) -> dict[str, Any]:
    """Run one bounded turn while keeping run and owner context server controlled."""
    options = _validate_mode_options(mode, analysis_options)
    trusted_user_id = user_id
    session = None
    if run_id is None and user_id is None:
        # Derive ownership from the session row itself (server-side);
        # never run unscoped for a missing/ownerless session (CR3-22).
        try:
            session = get_session(db, session_id)
        except Exception:
            session = None
        if session is not None and getattr(session, "user_id", None):
            trusted_user_id = str(session.user_id)
        elif session is not None:
            raise PermissionError(
                "The agent requires a run or an authenticated user context.")
        # session None with a real DB: downstream persistence/tools
        # fail closed on the missing session; internal trusted
        # callers (tests/workers) keep their contract.
    if run_id is not None:
        analysis_run = get_run(db, run_id)
        session = get_session(db, session_id)
        if (
            analysis_run is None
            or session is None
            or str(analysis_run.session_id) != str(session_id)
            or str(analysis_run.requested_by) != str(session.user_id)
            or (trusted_user_id is not None and str(analysis_run.requested_by) != str(trusted_user_id))
        ):
            raise PermissionError("The analysis run is not available to this session owner.")
        trusted_user_id = str(analysis_run.requested_by)
    elif trusted_user_id is not None:
        session = get_session(db, session_id)
        if session is None or str(session.user_id) != str(trusted_user_id):
            raise PermissionError("The session is not available to the authenticated user.")

    if not user_message_persisted:
        create_message(db, session_id=session_id, role="user", content=user_message)
    history = load_history(db, session_id)
    target = getattr(session, "target_column", None) if session is not None else None
    if run_id:
        emit_event(
            db,
            run_id,
            "planning.started",
            step="planning",
            progress=_run_progress(db, run_id),
            message="Preparing the request plan.",
            payload={"mode": mode},
        )
    approved_dr_options = None
    approved_composition = None
    approved_image_training = False
    if run_id and (
        user_message == "Execute the approved analysis plan."
        or options.get("execute_approved_plan") is True
    ):
        saved_plan = get_latest_plan_for_run(db, run_id)
        if saved_plan is not None and saved_plan.approval_status == "approved" and isinstance(saved_plan.plan_json, dict):
            if saved_plan.plan_json.get("kind") == "image_classification_training":
                approved_image_training = True
            elif saved_plan.plan_json.get("task_type") == "dimensionality_reduction":
                approved_dr_options = {
                    key: value for key, value in saved_plan.plan_json.get("options", {}).items()
                    if key != "operation_kind"
                }
            elif saved_plan.plan_json.get("task_type") == "targetless_composition":
                approved_composition = saved_plan.plan_json.get("execution_configuration")
    plan = prepare_request_plan(
        session_id=session_id,
        user_message=user_message,
        mode=mode,
        analysis_options=options,
        current_target=target,
        approved_dimensionality_reduction=approved_dr_options,
        approved_composition=approved_composition,
        modality=(getattr(session, "modality", "tabular") or "tabular")
        if session is not None else "tabular",
        approved_image_training=approved_image_training,
    )
    if run_id and plan.feature_selection_opt_out:
        # Persist the refusal on the run before any tool executes, so Core
        # execution (which reads run config) cannot apply the Auto selector
        # even if this turn is retried or replayed.
        from app.db.models import AnalysisRun

        persisted_run = db.get(AnalysisRun, run_id)
        if persisted_run is not None:
            updated_config = dict(persisted_run.config_json or {})
            updated_config["feature_selection_opt_out"] = {
                "opted_out": True,
                "source": "user_request",
                "reason": (
                    "Automatic feature selection was turned off because the "
                    "user asked to train without feature selection."
                ),
            }
            persisted_run.config_json = updated_config
            db.commit()
    if run_id:
        emit_event(
            db,
            run_id,
            "planning.completed",
            step="planning",
            progress=5,
            message="The request plan is ready.",
            payload={"intent": plan.intent, "mode": mode},
        )
    messages: list[dict[str, Any]] = [{
        "role": "system",
        "content": build_system_prompt(
            mode=mode,
            request_plan=plan.to_prompt_dict(),
            analysis_options=options,
        ),
    }]
    # Recent history is already scoped to this session; only retain complete
    # tool exchanges accepted by memory.load_history.
    messages.extend(history)
    tools = get_tool_schemas(set(plan.allowed_tools))

    all_tool_calls: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    seen_calls: set[str] = set()
    # ML-23: fingerprints of expensive calls actually attempted this
    # turn (success or not); the process-wide in-flight registry above
    # is what blocks retries while one is still running.
    attempted_expensive_calls: set[str] = set()
    successful_tools: set[str] = set()
    final_content = ""
    iterations = 0
    tool_call_count = 0
    terminal_status = "completed"
    cancellation_observed = False
    failure_code: str | None = None
    # ML-13: per-turn token budget accounting.
    token_budget = int(settings.AGENT_TURN_TOKEN_BUDGET)
    token_usage = {
        "budget": token_budget,
        "used": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "estimated_calls": 0,
        "llm_calls": 0,
        "retry_attempts": 0,
        # Honest naming: "used" mixes provider-reported usage with
        # script-aware estimates and includes failed retry attempts.
        "accounting": "provider_reported_or_estimated_including_retries",
    }

    for iteration in range(1, settings.AGENT_MAX_ITERATIONS + 1):
        iterations = iteration
        if token_usage["used"] >= token_budget:
            terminal_status = (
                "partial_success"
                if any(item.get("success") for item in completed)
                else "incomplete"
            )
            failure_code = "token_budget_exceeded"
            final_content = (
                "The request stopped because the Agent reached its "
                f"per-turn token budget ({token_budget} tokens). "
                "Confirmed earlier tool results were preserved: "
                + _confirmed_result_summary(completed)
            )
            break
        if is_cancellation_requested(run_id):
            terminal_status = "cancelled"
            final_content = "The run was cancelled at a safe checkpoint. Completed results remain available."
            break
        if run_id:
            emit_event(
                db,
                run_id,
                "step.progress",
                step="thinking",
                progress=_run_progress(db, run_id),
                message="Preparing the next response.",
            )
        # ML-M4: the budget is a cap, not post-hoc accounting.
        # Estimate the full prompt (messages + tool schemas,
        # script-aware) before calling; refuse the call if the
        # prompt alone would exceed what remains, and cap the
        # completion with max_tokens for the rest.
        estimated_prompt_tokens = estimate_token_count(messages, tools)
        remaining_tokens = token_budget - token_usage["used"]
        if estimated_prompt_tokens >= remaining_tokens:
            terminal_status = (
                "partial_success"
                if any(item.get("success") for item in completed)
                else "incomplete"
            )
            failure_code = "token_budget_exceeded"
            final_content = (
                "The request stopped because the next Agent call "
                f"(~{estimated_prompt_tokens} prompt tokens) would "
                f"exceed its per-turn token budget ({token_budget} "
                f"tokens; {token_usage['used']} used). Confirmed "
                "earlier tool results were preserved: "
                + _confirmed_result_summary(completed)
            )
            break
        _close_db_if_open(db)
        attempt_sink: list[dict[str, Any]] = []
        try:
            _chat_kwargs: dict[str, Any] = {}
            if "attempt_sink" in inspect.signature(chat).parameters:
                _chat_kwargs["attempt_sink"] = attempt_sink
            response = await asyncio.wait_for(
                chat(
                    messages=messages, tools=tools, provider=provider,
                    max_tokens=remaining_tokens - estimated_prompt_tokens,
                    **_chat_kwargs,
                ),
                timeout=settings.AGENT_LLM_TIMEOUT_SECONDS,
            )
            model_message = extract_message(response)
        except (TimeoutError, AgentConfigurationError, MalformedAgentResponse, RuntimeError, ValueError) as exc:
            # M10: failed attempts still consumed prompt tokens.
            for _attempt in attempt_sink:
                _retry_tokens = int(_attempt.get("estimated_prompt_tokens") or 0)
                token_usage["used"] += _retry_tokens
                token_usage["prompt_tokens"] += _retry_tokens
                token_usage["llm_calls"] += 1
                token_usage["estimated_calls"] += 1
                if _attempt.get("failed"):
                    token_usage["retry_attempts"] += 1
            failure_code = getattr(exc, "code", None)
            logger.warning(
                "Pipeline Agent response failed (run_id=%s error_type=%s)",
                run_id,
                type(exc).__name__,
            )
            if completed:
                terminal_status = "partial_success"
                final_content = (
                    "The backend operation completed, but the Agent could not finish "
                    "the conversational summary. Confirmed results: "
                    + _confirmed_result_summary(completed)
                )
            else:
                terminal_status = "failed"
                final_content = str(exc)
            break

        if is_cancellation_requested(run_id):
            terminal_status = "cancelled"
            final_content = "The run was cancelled at a safe checkpoint. Completed results remain available."
            break

        # M10: count failed retry attempts (prompt estimate) in
        # addition to the successful response's reported usage.
        for _attempt in attempt_sink:
            if _attempt.get("failed"):
                _retry_tokens = int(_attempt.get("estimated_prompt_tokens") or 0)
                token_usage["used"] += _retry_tokens
                token_usage["prompt_tokens"] += _retry_tokens
                token_usage["llm_calls"] += 1
                token_usage["estimated_calls"] += 1
                token_usage["retry_attempts"] += 1
        usage = extract_usage(response)
        token_usage["llm_calls"] += 1
        if usage["estimated"]:
            # Provider reported no usage: script-aware estimate over
            # messages, tool schemas, response content, and tool
            # calls so the budget still bounds the turn (ML-M4).
            estimated = max(
                1,
                estimate_token_count(
                    messages, tools,
                    model_message.get("content") or "",
                    model_message.get("tool_calls") or [],
                ),
            )
            usage = {
                "prompt_tokens": estimated,
                "completion_tokens": 0,
                "total_tokens": estimated,
                "estimated": True,
            }
            token_usage["estimated_calls"] += 1
        token_usage["prompt_tokens"] += int(usage["prompt_tokens"])
        token_usage["completion_tokens"] += int(usage["completion_tokens"])
        token_usage["used"] += int(usage["total_tokens"])

        content = model_message.get("content") or ""
        tool_calls = model_message.get("tool_calls") or []
        if tool_calls and token_usage["used"] >= token_budget:
            terminal_status = (
                "partial_success"
                if any(item.get("success") for item in completed)
                else "incomplete"
            )
            failure_code = "token_budget_exceeded"
            final_content = (
                "The request stopped because the Agent reached its "
                f"per-turn token budget ({token_budget} tokens; "
                f"{token_usage['used']} used). No further tools were "
                "executed. Confirmed earlier tool results were "
                "preserved: " + _confirmed_result_summary(completed)
            )
            break
        if not tool_calls:
            if plan.requires_expensive_execution and not any(
                item.get("success") is True and item.get("name") in _EXPENSIVE_TOOLS
                for item in completed
            ):
                terminal_status = "incomplete"
                failure_code = "operation_not_confirmed"
                final_content = "The analysis did not start because no requested work was confirmed. Try again or adjust the request."
            else:
                final_content = content.strip() or "I could not produce a response. Please rephrase your request."
            break

        all_tool_calls.extend(tool_calls)
        from app.core.source_url import scrub_sensitive

        create_message(
            db,
            session_id=session_id,
            role="assistant",
            content=content,
            tool_calls={"calls": scrub_sensitive(tool_calls)},
        )
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
        })
        tool_results_for_turn: list[tuple[str, dict[str, Any], str]] = []
        turn_failed = False

        for tool_call in tool_calls:
            tool_call_count += 1
            function = tool_call.get("function") or {}
            tool_name = str(function.get("name") or "")
            tool_call_id = str(tool_call.get("id") or "")
            try:
                if tool_call_count > settings.AGENT_MAX_TOOL_CALLS:
                    raise ToolValidationError(
                        "The maximum number of tool calls for this request has been reached."
                    )
                arguments = _parse_tool_arguments(function.get("arguments"))
                arguments = _apply_trusted_options(tool_name, arguments, options, plan, user_message=user_message)
                arguments = validate_tool_arguments(tool_name, arguments)
                if tool_name not in plan.allowed_tools:
                    raise UnknownToolError(
                        f"Tool '{tool_name}' is not enabled for this request. Ask the user before changing the requested operation."
                    )
                fingerprint = _call_fingerprint(tool_name, arguments)
                if fingerprint in seen_calls:
                    raise ToolValidationError(
                        "This identical tool call already ran in this request. Use its recorded result instead of repeating it."
                    )
                if (
                    tool_name in plan.execution_order
                    and len(plan.execution_order) > 1
                    and tool_name != plan.execution_order[0]
                    and plan.execution_order[0] in {"inspect_dataset", "get_session_status", "inspect_image_dataset"}
                    and plan.execution_order[0] not in successful_tools
                ):
                    raise _PrerequisiteRequired(
                        f"Call {plan.execution_order[0]} first so the plan uses current session data."
                    )
                if tool_name in _EXPENSIVE_TOOLS and any(
                    item.get("name") in _EXPENSIVE_TOOLS and item.get("success")
                    for item in completed
                ):
                    raise ToolValidationError(
                        "This expensive operation already succeeded in this request and will not be repeated."
                    )
                if tool_name in _EXPENSIVE_TOOLS:
                    # ML-23: check for a still-running expensive call
                    # (e.g. one that timed out earlier) before any
                    # retry, instead of duplicating its work.
                    inflight = _inflight_expensive_tool(session_id)
                    if inflight is not None:
                        run_status = None
                        if run_id:
                            active_run = get_run(db, run_id)
                            run_status = getattr(active_run, "status", None)
                        already = fingerprint in attempted_expensive_calls
                        raise ToolValidationError(
                            f"{inflight} is still running in the background "
                            "for this session"
                            + (" (already attempted in this request)" if already else "")
                            + (f" (run status: {run_status})" if run_status else "")
                            + "; check the run status and wait for it to "
                            "finish before retrying an expensive operation."
                        )
            except (json.JSONDecodeError, ToolValidationError, TypeError, ValueError) as exc:
                error_type = "PrerequisiteRequired" if isinstance(exc, _PrerequisiteRequired) else type(exc).__name__
                error = _error_result(tool_name or "unknown", str(exc), error_type)
                result_text = format_tool_result(tool_name or "unknown", error)
                create_message(
                    db,
                    session_id=session_id,
                    role="tool",
                    content=result_text,
                    tool_results={"tool_call_id": tool_call_id, "tool": tool_name or "unknown"},
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": result_text,
                })
                tool_results_for_turn.append((tool_name, error, tool_call_id))
                completed.append({"name": tool_name or "unknown", "arguments": {}, "result": error, "success": False, "attempted": False})
                turn_failed = True
                continue

            execution_attempted = False
            if run_id and is_cancellation_requested(run_id):
                cancellation_observed = True
                result = _error_result(
                    tool_name,
                    "The operation was not started because cancellation was requested.",
                    "CancellationRequested",
                )
            elif turn_failed and tool_name in _EXPENSIVE_TOOLS:
                result = _error_result(
                    tool_name,
                    "This call was not executed because an earlier call in the same tool batch failed.",
                    "PriorToolCallFailed",
                )
            else:
                if run_id:
                    emit_event(
                        db,
                        run_id,
                        "tool.started",
                        step=tool_name,
                        progress=_run_progress(db, run_id),
                        message=f"Executing {tool_name}.",
                    )
                try:
                    _close_db_if_open(db)
                    future = asyncio.create_task(
                        run_in_threadpool(
                            _execute_tool_in_fresh_session,
                            session_id,
                            tool_name,
                            arguments,
                            run_id=run_id,
                            user_id=trusted_user_id,
                            report_mode=report_mode,
                        )
                    )
                    # ML-23: record the attempt before awaiting, so a
                    # timeout leaves an in-flight record that blocks
                    # duplicate expensive work until it finishes.
                    execution_attempted = True
                    if tool_name in _EXPENSIVE_TOOLS:
                        attempted_expensive_calls.add(
                            _call_fingerprint(tool_name, arguments)
                        )
                        _record_inflight_expensive(session_id, tool_name, future)
                    result = await asyncio.wait_for(
                        asyncio.shield(future),
                        timeout=settings.AGENT_TOOL_TIMEOUT_SECONDS,
                    )
                except TimeoutError:
                    # Free the agent (CR3-22): a thread cannot be
                    # killed, but we stop waiting on it, declare the
                    # operation still-running/unknown, and log its
                    # eventual outcome via callback instead of holding
                    # the run/Celery worker indefinitely.
                    if run_id:
                        emit_event(
                            db,
                            run_id,
                            "tool.waiting_for_completion",
                            step=tool_name,
                            progress=_run_progress(db, run_id),
                            message=(
                                f"{tool_name} exceeded its timeout; the "
                                "agent stopped waiting and the operation "
                                "may still complete in the background."
                            ),
                            payload={"operation_still_running": True},
                        )
                    logger.warning(
                        "Tool exceeded timeout; agent freed, operation "
                        "continues in background (tool=%s run_id=%s)",
                        tool_name, run_id,
                    )

                    def _log_late_outcome(done, _tool=tool_name, _run=run_id):
                        exc = done.exception() if not done.cancelled() else None
                        logger.warning(
                            "Timed-out tool finished late (tool=%s "
                            "run_id=%s error_type=%s)",
                            _tool, _run,
                            type(exc).__name__ if exc else None)

                    future.add_done_callback(_log_late_outcome)
                    result = _error_result(
                        tool_name,
                        "The operation exceeded its timeout and may "
                        "still complete in the background; check the "
                        "run status before retrying.",
                        "ToolTimeout",
                    )
                    result["operation_still_running"] = not future.done()
                except Exception as exc:
                    logger.exception(
                        "Pipeline tool execution failed (tool=%s run_id=%s error_type=%s)",
                        tool_name,
                        run_id,
                        type(exc).__name__,
                    )
                    result = _error_result(
                        tool_name,
                        "The backend operation failed unexpectedly. Check the run status before requesting another attempt.",
                        type(exc).__name__,
                    )

                if run_id and is_cancellation_requested(run_id):
                    cancellation_observed = True

            if not isinstance(result, dict):
                result = _error_result(
                    tool_name,
                    "The backend returned an invalid result.",
                    "InvalidToolResult",
                )
            result_text = format_tool_result(tool_name, result)
            create_message(
                db,
                session_id=session_id,
                role="tool",
                content=result_text,
                tool_results={"tool_call_id": tool_call_id, "tool": tool_name},
            )
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result_text,
            })
            succeeded = _tool_success(result)
            completed.append({
                "name": tool_name,
                "arguments": arguments,
                "result": result,
                "success": succeeded,
                "attempted": execution_attempted,
            })
            if succeeded:
                successful_tools.add(tool_name)
                try:
                    seen_calls.add(_call_fingerprint(tool_name, arguments))
                except Exception:
                    pass
            tool_results_for_turn.append((tool_name, result, tool_call_id))
            if run_id:
                emit_event(
                    db,
                    run_id,
                    "tool.completed",
                    step=tool_name,
                    progress=_run_progress(db, run_id),
                    message=(
                        f"{tool_name} completed."
                        if succeeded
                        else f"{tool_name} did not complete."
                    ),
                    payload={"success": succeeded},
                )
            if not succeeded:
                turn_failed = True

        if cancellation_observed:
            terminal_status = "cancelled"
            final_content = "The run was cancelled at a safe checkpoint. Completed results remain available."
            break

        if any(item.get("name") in {"propose_dimensionality_reduction_plan", "propose_composition_plan", "propose_image_training_plan"} and item.get("success") for item in completed):
            terminal_status = "awaiting_approval"
            final_content = "The analysis plan is ready for approval."
            break

        if turn_failed:
            if (
                len(tool_results_for_turn) == 1
                and tool_results_for_turn[0][1].get("error_type") == "PrerequisiteRequired"
                and iteration < settings.AGENT_MAX_ITERATIONS
            ):
                messages.append({
                    "role": "system",
                    "content": "Complete the required session planning step first, then continue this same request without repeating successful work.",
                })
                continue
            failed_name, failed_result, _ = next(
                (name, result, call_id)
                for name, result, call_id in tool_results_for_turn
                if not _tool_success(result)
            )
            if failed_result.get("error_type") == "TargetSelectionRequired" or failed_result.get("status") == "needs_input":
                terminal_status = "needs_input"
                final_content = _clarification(failed_result)
            else:
                terminal_status = "partial_success" if any(item.get("success") for item in completed) else "failed"
                final_content = _safe_failure(failed_name, failed_result, completed[:-1])
            break
        else:
            messages.append({
                "role": "system",
                "content": "Use the confirmed tool results above. Do not repeat successful work or claim any unreported outcome.",
            })
    else:
        terminal_status = "incomplete"
        final_content = (
            "The request is incomplete because the Agent reached its iteration limit. "
            "Confirmed earlier tool results were preserved: "
            + _confirmed_result_summary(completed)
        )

    if run_id:
        latest_run = get_run(db, run_id)
        if latest_run is not None and getattr(latest_run, "status", None) == "awaiting_approval":
            terminal_status = "awaiting_approval"
    user_response = build_agent_user_response(
        run_status=terminal_status,
        tool_results=completed,
        session_id=session_id,
        run_id=run_id or "",
        failure_code=failure_code,
        natural_language=final_content,
    )
    if user_response.outcome == "partial" and terminal_status == "completed":
        terminal_status = "partial_success"
        user_response = build_agent_user_response(
            run_status=terminal_status,
            tool_results=completed,
            session_id=session_id,
            run_id=run_id or "",
            failure_code=failure_code,
            natural_language=final_content,
        )
    final_content = user_response.summary
    create_message(db, session_id=session_id, role="assistant", content=final_content)

    if run_id:
        emit_event(
            db,
            run_id,
            (
                "step.cancelled"
                if terminal_status == "cancelled"
                else "step.completed"
                if terminal_status in {"completed", "needs_input", "partial_success"}
                else "step.failed"
            ),
            step="chat",
            progress=_run_progress(db, run_id),
            message=(
                "Agent response completed."
                if terminal_status in {"completed", "needs_input"}
                else "Run cancellation reached a safe checkpoint."
                if terminal_status == "cancelled"
                else "Agent response is incomplete; see confirmed results."
            ),
            payload={"agent_status": terminal_status},
        )

    return {
        "status": terminal_status,
        "analysis_status": (
            "success"
            if any(item.get("success") and item.get("name") in _EXPENSIVE_TOOLS for item in completed)
            else "not_run"
        ),
        "content": final_content,
        "user_response": user_response.model_dump(mode="json"),
        "tool_calls": all_tool_calls,
        "tool_results": completed,
        "iterations": iterations,
        "token_usage": token_usage,
        "mode": mode,
        "intent": plan.intent,
        "request_plan": plan.to_prompt_dict(),
    }
