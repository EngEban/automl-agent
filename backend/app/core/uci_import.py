from __future__ import annotations

from dataclasses import dataclass
import multiprocessing
from pathlib import Path
import pickle
import re
import socket
import ssl
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import unicodedata
from pathlib import PurePosixPath
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.core.artifact_signing import (
    read_verified_artifact_bytes,
    sign_artifact,
)
from app.config.settings import settings

UCI_HOST = "archive.ics.uci.edu"
UCI_FETCH_TIMEOUT_SECONDS = 60


class UCIImportError(Exception):
    """Base error for safe UCI Repository imports."""


class UCIInvalidReference(UCIImportError):
    """The supplied UCI name, ID, or URL is invalid."""


class UCIDatasetNotFound(UCIImportError):
    """No dataset matches the supplied UCI identifier."""


class UCIDatasetUnsupported(UCIImportError):
    """The repository record cannot be imported through ucimlrepo."""


class UCIImportTimeout(UCIImportError):
    """The UCI import exceeded its time limit."""


class UCIImportConnectionError(UCIImportError):
    """The UCI Repository could not be reached."""


class UCIImportTooLarge(UCIImportError):
    """The downloaded or materialized dataset exceeds the configured limit."""


class UCIImportFailure(UCIImportError):
    """The UCI client could not process the dataset."""


class UCIClientUnavailable(UCIImportError):
    """The ucimlrepo package is not installed in the backend environment."""


class UCIPreviewNotFound(UCIImportError):
    """The preview is missing, expired, or belongs to another user."""


class UCIPreviewInvalidTarget(UCIImportError):
    """The selected target column is not part of this dataset."""


@dataclass(frozen=True)
class UCIReference:
    kind: Literal["id", "name"]
    value: int | str


@dataclass
class UCIImportResult:
    frame: pd.DataFrame
    uci_id: int
    name: str
    description: str | None
    repository_url: str
    metadata: dict[str, Any]
    variables: list[dict[str, Any]]
    id_columns: list[str]
    target_columns: list[str]
    columns: list[dict[str, Any]]


def parse_uci_reference(reference: str) -> UCIReference:
    if not isinstance(reference, str):
        raise UCIInvalidReference
    value = reference.strip()
    if not value or len(value) > 2048 or any(
        unicodedata.category(char) == "Cc" for char in value
    ):
        raise UCIInvalidReference

    if value.startswith(("https://", "http://")):
        try:
            parsed = urllib.parse.urlsplit(value)
            port = parsed.port
        except ValueError as exc:
            raise UCIInvalidReference from exc
        match = re.fullmatch(r"/dataset/([1-9][0-9]*)(?:/[^/]+)?/?", parsed.path)
        if (
            parsed.scheme.lower() != "https"
            or parsed.hostname is None
            or parsed.hostname.lower() != UCI_HOST
            or parsed.username is not None
            or parsed.password is not None
            or port is not None
            or parsed.query
            or parsed.fragment
            or match is None
        ):
            raise UCIInvalidReference
        return _id_reference(match.group(1))

    if "://" in value or value.startswith("//"):
        raise UCIInvalidReference
    if UCI_HOST in value.casefold():
        raise UCIInvalidReference
    if re.fullmatch(r"-[0-9]+", value):
        raise UCIInvalidReference
    if re.fullmatch(r"[0-9]+", value):
        return _id_reference(value)
    if len(value) > 200:
        raise UCIInvalidReference
    return UCIReference(kind="name", value=value)


def _id_reference(raw_id: str) -> UCIReference:
    try:
        uci_id = int(raw_id)
    except ValueError as exc:
        raise UCIInvalidReference from exc
    if not 0 < uci_id <= 2_147_483_647:
        raise UCIInvalidReference
    return UCIReference(kind="id", value=uci_id)


def normalize_uci_dataset(dataset: Any, requested_reference: UCIReference) -> UCIImportResult:
    data = dataset.data
    features = _as_frame(getattr(data, "features", None))
    targets = _as_frame(getattr(data, "targets", None))
    ids = _as_frame(getattr(data, "ids", None))
    original = _as_frame(getattr(data, "original", None))

    for _frame in (features, targets, ids, original):
        if len(_frame.columns) > 2000 or len(_frame) > 2_000_000:
            raise UCIImportTooLarge
        if len(_frame) * max(1, len(_frame.columns)) > 50_000_000:
            raise UCIImportTooLarge
    source_size = _frame_size(original) if not original.empty else (
        _frame_size(features) + _frame_size(targets) + _frame_size(ids)
    )
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    if source_size > max_bytes:
        raise UCIImportTooLarge

    variables = _variable_records(getattr(dataset, "variables", None))
    variable_by_name = {
        str(variable.get("name")): variable
        for variable in variables
        if variable.get("name") is not None
    }
    id_columns = list(dict.fromkeys(
        [str(column) for column in ids.columns]
        + [
            str(variable.get("name"))
            for variable in variables
            if str(variable.get("role", "")).casefold() == "id"
            and variable.get("name") is not None
        ]
    ))
    target_columns = list(dict.fromkeys(
        str(variable.get("name"))
        for variable in variables
        if str(variable.get("role", "")).casefold() == "target"
        and variable.get("name") is not None
    ))

    pieces = [frame for frame in (features, targets) if not frame.empty]
    if not pieces:
        raise UCIDatasetUnsupported
    frame = pd.concat(pieces, axis=1)
    if frame.columns.duplicated().any():
        raise UCIImportFailure
    if any(not isinstance(column, str) or not column for column in frame.columns):
        raise UCIImportFailure

    headers = getattr(data, "headers", None)
    if headers is not None:
        header_order = [str(column) for column in list(headers)]
        ordered = [column for column in header_order if column in frame.columns]
        ordered.extend(column for column in frame.columns if column not in ordered)
        frame = frame.loc[:, ordered]

    actual_targets = [column for column in target_columns if column in frame.columns]
    id_columns = [column for column in id_columns if column not in frame.columns]
    metadata = _json_safe(getattr(dataset, "metadata", {}))
    if not isinstance(metadata, dict):
        metadata = {}
    raw_uci_id = metadata.get("uci_id")
    try:
        uci_id = int(raw_uci_id)
    except (TypeError, ValueError):
        if requested_reference.kind != "id":
            raise UCIImportFailure from None
        uci_id = int(requested_reference.value)
    if uci_id <= 0:
        raise UCIImportFailure
    if (
        requested_reference.kind == "id"
        and raw_uci_id is not None
        and uci_id != requested_reference.value
    ):
        raise UCIImportFailure
    if not metadata.get("data_url"):
        raise UCIDatasetUnsupported

    name = str(metadata.get("name") or f"UCI Dataset {uci_id}")
    repository_url = f"https://{UCI_HOST}/dataset/{uci_id}"
    description_value = metadata.get("abstract")
    description = str(description_value) if description_value else None
    metadata["uci_id"] = uci_id
    metadata["repository_url"] = repository_url

    columns = []
    for column in frame.columns:
        variable = variable_by_name.get(str(column), {})
        columns.append({
            "name": str(column),
            "role": "Target" if column in actual_targets else "Feature",
            "data_type": str(variable.get("type") or frame[column].dtype),
            "description": _optional_text(variable.get("description")),
            "units": _optional_text(variable.get("units")),
            "missing_count": int(frame[column].isna().sum()),
        })

    return UCIImportResult(
        frame=frame,
        uci_id=uci_id,
        name=name,
        description=description,
        repository_url=repository_url,
        metadata=metadata,
        variables=variables,
        id_columns=id_columns,
        target_columns=actual_targets,
        columns=columns,
    )


def fetch_uci_metadata(reference: UCIReference) -> dict[str, Any]:
    """Metadata-only UCI API lookup (no dataset download, CR3-04)."""
    import json as _json
    import urllib.parse as _parse
    import urllib.request as _request

    param = "id" if reference.kind == "id" else "name"
    url = f"https://{UCI_HOST}/api/dataset?{_parse.urlencode({param: reference.value})}"
    _validate_library_url(url)
    request = _request.Request(url, headers={"Accept": "application/json"})
    try:
        with _request.urlopen(request, timeout=30) as response:
            payload = response.read(1024 * 1024 + 1)
    except Exception as exc:
        raise UCIDatasetUnsupported from exc
    if len(payload) > 1024 * 1024:
        raise UCIImportTooLarge
    try:
        body = _json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise UCIDatasetUnsupported from exc
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, dict) or not data.get("data_url"):
        raise UCIDatasetUnsupported
    return data


def fetch_uci_dataset(reference: UCIReference) -> UCIImportResult:
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix="melyron-uci-") as directory:
        output_path = Path(directory) / "dataset.pkl"
        context = multiprocessing.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=_uci_fetch_worker,
            args=(
                reference.kind, reference.value, str(output_path),
                max_bytes, sender, True,
            ),
        )
        outcome: dict[str, Any] | None = None
        started = False
        try:
            process.start()
            started = True
            sender.close()
            process.join(UCI_FETCH_TIMEOUT_SECONDS)
            if process.is_alive():
                process.terminate()
                process.join(5)
                if process.is_alive():
                    process.kill()
                    process.join()
                raise UCIImportTimeout
            if not receiver.poll():
                raise UCIImportConnectionError
            outcome = receiver.recv()
        finally:
            receiver.close()
            sender.close()
            if started and process.is_alive():
                process.terminate()
                process.join(5)
        if outcome is None:
            raise UCIImportConnectionError
        _raise_worker_error(outcome)
        if not output_path.is_file() or output_path.stat().st_size > max_bytes:
            raise UCIImportTooLarge
        try:
            data = read_verified_artifact_bytes(
                output_path, kind="uci_worker_result",
                max_bytes=max_bytes,
            )
            result = pickle.loads(data)
        except Exception as exc:
            raise UCIImportFailure from exc
        if not isinstance(result, UCIImportResult):
            raise UCIImportFailure
        return result


def _raise_worker_error(outcome: dict[str, Any]) -> None:
    status = outcome.get("status")
    errors = {
        "client_unavailable": UCIClientUnavailable,
        "not_found": UCIDatasetNotFound,
        "unsupported": UCIDatasetUnsupported,
        "timeout": UCIImportTimeout,
        "connection": UCIImportConnectionError,
        "too_large": UCIImportTooLarge,
        "failure": UCIImportFailure,
    }
    error = errors.get(status)
    if error is not None:
        raise error
    if status != "ok":
        raise UCIImportFailure


def _uci_fetch_worker(
    reference_kind: Literal["id", "name"],
    reference_value: int | str,
    output_path: str,
    max_bytes: int,
    connection: Any,
    in_subprocess: bool = False,
) -> None:
    # The address-space cap lowers the hard limit irreversibly, so
    # it must only run in the spawned worker process; direct
    # in-process calls (tests) must not cap the host process.
    if in_subprocess:
        try:
            import resource

            _limit = max(1024**3, max_bytes * 8)
            resource.setrlimit(resource.RLIMIT_AS, (_limit, _limit))
        except Exception:
            pass
    try:
        download_state = _install_bounded_uci_transport(max_bytes)
    except Exception:
        connection.send({"status": "failure"})
        connection.close()
        return
    try:
        from ucimlrepo import DatasetNotFoundError, fetch_ucirepo
    except ImportError:
        connection.send({"status": "client_unavailable"})
        connection.close()
        return

    try:
        dataset = (
            fetch_ucirepo(id=int(reference_value))
            if reference_kind == "id"
            else fetch_ucirepo(name=str(reference_value))
        )
    except DatasetNotFoundError as exc:
        message = str(exc).casefold()
        if "not available for import" in message:
            status = "unsupported"
        elif "error reading data csv file" in message:
            if not download_state["data_requested"] or download_state["file_status"] == 404:
                status = "unsupported"
            elif download_state["file_error"] == "timeout":
                status = "timeout"
            else:
                status = "connection"
        else:
            status = "not_found"
        connection.send({"status": status})
        connection.close()
        return
    except TimeoutError:
        connection.send({"status": "timeout"})
        connection.close()
        return
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        status = "timeout" if isinstance(reason, (TimeoutError, socket.timeout)) else "connection"
        connection.send({"status": status})
        connection.close()
        return
    except UCIImportTooLarge:
        connection.send({"status": "too_large"})
        connection.close()
        return
    except UCIImportError:
        connection.send({"status": "failure"})
        connection.close()
        return
    except (ConnectionError, OSError):
        connection.send({"status": "connection"})
        connection.close()
        return

    try:
        result = normalize_uci_dataset(
            dataset,
            UCIReference(
                kind=reference_kind,
                value=reference_value,
            ),
        )
        with Path(output_path).open("wb") as output:
            pickle.dump(result, output, protocol=pickle.HIGHEST_PROTOCOL)
        sign_artifact(Path(output_path), kind="uci_worker_result")
        if Path(output_path).stat().st_size > max_bytes:
            Path(output_path).unlink(missing_ok=True)
            connection.send({"status": "too_large"})
            return
        connection.send({"status": "ok"})
    except UCIImportTooLarge:
        connection.send({"status": "too_large"})
    except UCIDatasetUnsupported:
        connection.send({"status": "unsupported"})
    except Exception:
        try:
            connection.send({"status": "failure"})
        except (BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


def _install_bounded_uci_transport(max_bytes: int) -> dict[str, Any]:
    download_state: dict[str, Any] = {
        "data_requested": False,
        "file_status": None,
        "file_error": None,
        "aggregate_remaining": max_bytes,
    }

    class UCIOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, request, file_pointer, code, message, headers, new_url):
            _validate_library_url(new_url)
            return super().redirect_request(
                request, file_pointer, code, message, headers, new_url
            )

    def bounded_urlopen(
        url,
        data=None,
        timeout=socket._GLOBAL_DEFAULT_TIMEOUT,
        *,
        context=None,
        cafile=None,
        capath=None,
        cadefault=False,
    ):
        request_url = (
            url.full_url if isinstance(url, urllib.request.Request) else str(url)
        )
        _validate_library_url(request_url)
        if urllib.parse.urlsplit(request_url).path.startswith("/static/public/"):
            download_state["data_requested"] = True
        if timeout is socket._GLOBAL_DEFAULT_TIMEOUT:
            timeout = UCI_FETCH_TIMEOUT_SECONDS
        else:
            timeout = min(float(timeout), UCI_FETCH_TIMEOUT_SECONDS)
        if context is None and (cafile or capath):
            context = ssl.create_default_context(cafile=cafile, capath=capath)
        opener = urllib.request.build_opener(
            UCIOnlyRedirectHandler(),
            urllib.request.HTTPSHandler(context=context),
        )
        try:
            response = opener.open(url, data=data, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if download_state["data_requested"]:
                download_state["file_status"] = exc.code
                download_state["file_error"] = "http"
            raise
        except urllib.error.URLError as exc:
            if download_state["data_requested"]:
                reason = getattr(exc, "reason", None)
                download_state["file_error"] = (
                    "timeout"
                    if isinstance(reason, (TimeoutError, socket.timeout))
                    else "connection"
                )
            raise
        return _BoundedResponse(response, max_bytes, download_state)

    urllib.request.urlopen = bounded_urlopen
    return download_state


def _validate_library_url(url: str) -> None:
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise UCIInvalidReference from exc
    path = urllib.parse.unquote(parsed.path)
    is_api = path == "/api/dataset"
    path_parts = PurePosixPath(path).parts
    is_file = (
        path.startswith("/static/public/")
        and ".." not in path_parts
        and "\\" not in path
    )
    if (
        parsed.scheme.lower() != "https"
        or parsed.hostname is None
        or parsed.hostname.lower() != UCI_HOST
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or not (is_api or is_file)
    ):
        raise UCIInvalidReference


class _BoundedResponse:
    def __init__(self, response: Any, max_bytes: int, state: dict | None = None):
        self._response = response
        self._max_bytes = max_bytes
        self._bytes_read = 0
        self._state = state

    def _account(self, count: int) -> None:
        # Aggregate budget across metadata+data+redirects (CR3-11).
        if self._state is not None:
            self._state["aggregate_remaining"] -= count
            if self._state["aggregate_remaining"] < 0:
                raise UCIImportTooLarge

    def read(self, size: int = -1) -> bytes:
        remaining = self._max_bytes - self._bytes_read
        read_size = remaining + 1 if size < 0 else min(size, remaining + 1)
        content = self._response.read(read_size)
        self._bytes_read += len(content)
        self._account(len(content))
        if self._bytes_read > self._max_bytes:
            raise UCIImportTooLarge
        return content

    def readinto(self, buffer: bytearray) -> int:
        content = self.read(len(buffer))
        buffer[: len(content)] = content
        return len(content)

    def readline(self, size: int = -1) -> bytes:
        remaining = self._max_bytes - self._bytes_read
        read_size = remaining + 1 if size < 0 else min(size, remaining + 1)
        content = self._response.readline(read_size)
        self._bytes_read += len(content)
        self._account(len(content))
        if self._bytes_read > self._max_bytes:
            raise UCIImportTooLarge
        return content

    def close(self) -> None:
        self._response.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def __getattr__(self, name: str):
        return getattr(self._response, name)


def _as_frame(value: Any) -> pd.DataFrame:
    return value if isinstance(value, pd.DataFrame) else pd.DataFrame()


def _frame_size(frame: pd.DataFrame) -> int:
    return int(frame.memory_usage(index=True, deep=True).sum()) if not frame.empty else 0


def _variable_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, pd.DataFrame):
        records = value.to_dict(orient="records")
    elif isinstance(value, list):
        records = value
    else:
        records = []
    return [
        _json_safe(record)
        for record in records
        if isinstance(record, dict)
    ]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "to_dict"):
        return _json_safe(value.to_dict())
    return str(value)


def _optional_text(value: Any) -> str | None:
    normalized = _json_safe(value)
    return str(normalized) if normalized not in (None, "") else None
