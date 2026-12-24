"""Deterministic local OpenAI-compatible provider used only by E2E containers."""
from __future__ import annotations

import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit


_MAX_REQUEST_BYTES = 1_000_000
_TARGET_MARKER = re.compile(r"MELYRON_E2E_TARGET=([^\r\n]+)")
_TASK_MARKER = re.compile(r"MELYRON_E2E_TASK=(classification|regression)")
_TOOL_MARKER = re.compile(r"MELYRON_E2E_TOOL=([a-z][a-z0-9_]{0,63})")


def _message_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict)
    )


def _planning_context(messages: list[dict[str, Any]]) -> tuple[list[str], str | None]:
    columns: list[str] = []
    saved_target = None
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            continue
        try:
            value = json.loads(content)
        except (TypeError, ValueError):
            continue
        if not isinstance(value, dict):
            continue
        metadata = value.get("dataset_metadata")
        if not isinstance(metadata, dict):
            continue
        raw_columns = metadata.get("columns")
        if isinstance(raw_columns, list):
            columns = [
                item["name"]
                for item in raw_columns
                if isinstance(item, dict) and isinstance(item.get("name"), str)
            ]
        saved_target = metadata.get("saved_target")
        break
    return columns, saved_target if isinstance(saved_target, str) else None


def _target(messages: list[dict[str, Any]]) -> str:
    text = _message_text(messages)
    marked = _TARGET_MARKER.search(text)
    columns, saved_target = _planning_context(messages)
    requested = marked.group(1).strip()[:256] if marked else None
    if requested and (not columns or requested in columns):
        return requested
    if saved_target and (not columns or saved_target in columns):
        return saved_target
    return columns[0] if columns else "target"


def _plan(messages: list[dict[str, Any]]) -> dict[str, Any]:
    text = _message_text(messages)
    task_match = _TASK_MARKER.search(text)
    columns, _saved_target = _planning_context(messages)
    task_type = task_match.group(1) if task_match else "classification"
    return {
        "options": {
            "target_column": _target(messages),
            "task_type": task_type,
            "feature_selection": None,
            "preprocessing": None,
            "model_selection": None,
            "cv_folds": None,
            "cv_scoring": None,
            "tuning_enabled": None,
            "tuning_trials": None,
        },
        "summary": "Deterministic E2E plan; no training has been run.",
        "setting_explanations": [],
    }


def _first_tool(payload: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return None
    text = _message_text(messages)
    marker = _TOOL_MARKER.search(text)
    marked_name = marker.group(1) if marker else None
    selected = None
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if name == marked_name:
            selected = tool
            break
        if selected is None:
            selected = tool
    return selected


def _tool_arguments(tool: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    function = tool.get("function", {})
    name = function.get("name")
    target = _target(messages)
    text = _message_text(messages)
    task_match = _TASK_MARKER.search(text)
    task_type = task_match.group(1) if task_match else "classification"
    defaults: dict[str, dict[str, Any]] = {
        "set_target_column": {"column": target},
        "propose_plan": {
            "target_column": target,
            "task_type": task_type,
            "reasoning": "Deterministic E2E fixture selected this plan.",
        },
        "train_models": {"target_column": target, "task_type": task_type},
        "rerun_pipeline": {
            "target_column": target,
            "task_type": task_type,
            "report_type": "machine_learning_analysis",
            "language": "English",
        },
    }
    arguments = defaults.get(name, {})
    parameters = function.get("parameters", {})
    required = parameters.get("required", []) if isinstance(parameters, dict) else []
    properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    for required_name in required:
        if required_name not in arguments and required_name in properties:
            definition = properties[required_name]
            if isinstance(definition, dict) and isinstance(definition.get("enum"), list):
                arguments[required_name] = definition["enum"][0]
            elif definition.get("type") == "string":
                arguments[required_name] = f"e2e-{required_name}"
            elif definition.get("type") == "boolean":
                arguments[required_name] = False
            elif definition.get("type") == "integer":
                arguments[required_name] = 1
            elif definition.get("type") == "number":
                arguments[required_name] = 0
            elif definition.get("type") == "array":
                arguments[required_name] = []
            elif definition.get("type") == "object":
                arguments[required_name] = {}
    return arguments


def _schema_sample(schema: Any) -> Any:
    """Build a small deterministic value for generic provider capability probes."""
    if not isinstance(schema, dict):
        return None
    alternatives = schema.get("anyOf") or schema.get("oneOf")
    if isinstance(alternatives, list) and alternatives:
        non_null = [item for item in alternatives if item.get("type") != "null"]
        return _schema_sample(non_null[0] if non_null else alternatives[0])
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        schema_type = next((item for item in schema_type if item != "null"), "null")
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return schema["enum"][0]
    if schema_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", list(properties))
        return {
            key: _schema_sample(properties[key])
            for key in required
            if key in properties
        }
    if schema_type == "array":
        count = int(schema.get("minItems", 0))
        return [_schema_sample(schema.get("items", {})) for _ in range(min(count, 3))]
    if schema_type == "string":
        return "e2e".ljust(min(int(schema.get("minLength", 0)), 32), "x")
    if schema_type == "integer":
        return int(schema.get("minimum", 0))
    if schema_type == "number":
        return float(schema.get("minimum", 0))
    if schema_type == "boolean":
        return True
    return None


def _completion(payload: dict[str, Any]) -> dict[str, Any]:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        messages = []
    previous_tool_result = any(
        isinstance(message, dict) and message.get("role") in {"tool", "function"}
        for message in messages
    )
    if previous_tool_result:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "Deterministic E2E Agent response completed.",
        }
        finish_reason = "stop"
    elif payload.get("tools"):
        tool = _first_tool(payload, messages)
        if tool is None:
            message = {"role": "assistant", "content": "No E2E tool was available."}
            finish_reason = "stop"
        else:
            function = tool["function"]
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_melyron_e2e_1",
                        "type": "function",
                        "function": {
                            "name": function["name"],
                            "arguments": json.dumps(
                                _tool_arguments(tool, messages), separators=(",", ":")
                            ),
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
    elif isinstance(payload.get("response_format"), dict):
        response_format = payload["response_format"]
        json_schema = response_format.get("json_schema")
        schema_name = json_schema.get("name") if isinstance(json_schema, dict) else None
        schema = json_schema.get("schema") if isinstance(json_schema, dict) else None
        content = (
            _plan(messages)
            if schema_name == "standard_execution_plan"
            else _schema_sample(schema) if isinstance(schema, dict)
            else {"ok": True}
        )
        message = {"role": "assistant", "content": json.dumps(content, separators=(",", ":"))}
        finish_reason = "stop"
    else:
        message = {"role": "assistant", "content": "Deterministic E2E provider response."}
        finish_reason = "stop"

    return {
        "id": "chatcmpl-melyron-e2e",
        "object": "chat.completion",
        "created": 0,
        "model": payload.get("model", "melyron-e2e-mock"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class MockProviderHandler(BaseHTTPRequestHandler):
    server_version = "MelyronE2EMock/1.0"

    def _send_json(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(200, {"status": "healthy", "provider": "melyron-e2e-mock"})
        elif path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": "melyron-e2e-mock", "object": "model", "owned_by": "local"}],
                },
            )
        else:
            self._send_json(404, {"error": {"message": "Not found"}})

    def do_POST(self) -> None:  # noqa: N802
        if urlsplit(self.path).path not in {"/v1/chat/completions", "/chat/completions"}:
            self._send_json(404, {"error": {"message": "Not found"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= _MAX_REQUEST_BYTES:
                raise ValueError("invalid content length")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("request must be a JSON object")
        except (ValueError, TypeError, json.JSONDecodeError):
            self._send_json(400, {"error": {"message": "Invalid E2E mock request"}})
            return
        self._send_json(200, _completion(payload))

    def log_message(self, _format: str, *_args: Any) -> None:
        # Avoid logging prompts, which may include user or dataset metadata.
        return


def main() -> None:
    if os.getenv("MELYRON_E2E_MOCK_PROVIDER") != "1":
        raise SystemExit("The mock provider only runs when MELYRON_E2E_MOCK_PROVIDER=1.")
    server = ThreadingHTTPServer(("0.0.0.0", 8080), MockProviderHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
