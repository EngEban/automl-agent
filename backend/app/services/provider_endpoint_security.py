"""Endpoint validation and DNS-pinned destination selection for explicit tests."""
from __future__ import annotations

import asyncio
import ipaddress
import socket
import threading
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from app.config.settings import is_remote_deployment, settings
from app.core.ip_safety import is_metadata_ip, is_public_ip, unwrap_mapped
from app.services.provider_errors import ProviderManagementError
from app.services.provider_registry import get_provider


_BLOCKED_METADATA_NAMES = frozenset({
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
})


@dataclass(frozen=True)
class PinnedEndpoint:
    base_url: str
    host_header: str
    sni_hostname: str | None
    scheme: str
    pinned_ip: str


def openai_compatible_headers(
    endpoint: PinnedEndpoint,
    *,
    credential: str | None = None,
    provider_id: str | None = None,
    configuration: dict | None = None,
) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        # Audit Low (gzip): never invite content-encoding. httpx
        # decompresses before the byte caps in the callers see the
        # body, and one compressed chunk can expand far past the cap
        # before it is checked. Callers also reject encoded replies.
        "Accept-Encoding": "identity",
        "Content-Type": "application/json",
        "Host": endpoint.host_header,
    }
    
    if credential:
        headers["Authorization"] = f"Bearer {credential}"
    
    # Force this header for Ollama to bypass ngrok warning pages
    if provider_id == "ollama":
        headers["ngrok-skip-browser-warning"] = "true"
        
    return headers


def content_encoding_is_identity(headers) -> bool:
    """True when a provider reply carries no content-encoding.

    Encoded (gzip/deflate/br) replies are rejected by provider
    callers instead of decompressed: the byte caps must bound the
    bytes actually materialized, and decompression happens inside
    httpx before those caps run (audit Low).
    """
    value = ""
    try:
        value = headers.get("content-encoding") or ""
    except AttributeError:
        return False
    return value.strip().casefold() in {"", "identity"}


def openai_chat_completions_url(endpoint: PinnedEndpoint) -> str:
    parsed = urlsplit(endpoint.base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        completion_path = path
    elif path.endswith("/v1"):
        completion_path = path + "/chat/completions"
    else:
        completion_path = path + "/v1/chat/completions"
    origin = endpoint.base_url[:len(endpoint.base_url) - len(parsed.path)]
    return origin + completion_path


def _local_endpoints_allowed() -> bool:
    """Loopback providers are a local-dev feature, not a hosted default.

    ALLOW_LOCAL_PROVIDER_ENDPOINTS never overrides a remote posture
    (BE-5): startup validation rejects that combination, and this
    check stays safe even if settings are mutated at runtime.
    """
    return not is_remote_deployment(settings)


def _parsed_endpoint(provider_id: str, endpoint_url: str):
    definition = get_provider(provider_id)
    if definition is None:
        raise ProviderManagementError(
            "unsupported_provider", "Select a provider from the supported catalog.", 422,
        )
    if not isinstance(endpoint_url, str) or not endpoint_url.strip():
        raise ProviderManagementError(
            "endpoint_required", "This provider requires an endpoint URL.", 422,
        )
    if len(endpoint_url) > 2048 or any(ord(char) < 32 for char in endpoint_url):
        raise ProviderManagementError(
            "invalid_endpoint", "The endpoint URL is invalid.", 422,
        )
    try:
        parsed = urlsplit(endpoint_url.strip())
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ProviderManagementError(
            "invalid_endpoint", "The endpoint URL is invalid.", 422,
        ) from None

    if parsed.scheme.casefold() not in {"http", "https"}:
        raise ProviderManagementError(
            "unsupported_endpoint_scheme", "Endpoint URLs must use HTTP or HTTPS.", 422,
        )
    if not hostname or parsed.username is not None or parsed.password is not None:
        raise ProviderManagementError(
            "invalid_endpoint", "Endpoint URLs must not contain user or password information.", 422,
        )
    if parsed.query or parsed.fragment:
        raise ProviderManagementError(
            "endpoint_query_not_allowed",
            "Endpoint URLs must not contain query parameters or fragments.",
            422,
        )

    host = hostname.rstrip(".").casefold()
    is_ollama = provider_id == "ollama"
    if host == "localhost" and not _local_endpoints_allowed():
        raise ProviderManagementError(
            "local_endpoint_disabled",
            "Local provider endpoints are disabled in hosted deployments. "
            "They are available only in an isolated single-tenant "
            "deployment running with DEPLOYMENT_MODE=local.",
            422,
        )
    if host in _BLOCKED_METADATA_NAMES or host.endswith((".internal", ".localhost", ".local")):
        if definition.endpoint_mode == "custom_openai_compatible" or is_ollama:
            raise ProviderManagementError(
                "unsafe_endpoint", "The endpoint resolves to a reserved internal destination.", 422,
            )

    local_mode = (
        definition.endpoint_mode == "local_openai_compatible"
        and not is_ollama
    )
    if not local_mode and not is_ollama and parsed.scheme.casefold() != "https":
        raise ProviderManagementError(
            "https_required", "Remote custom endpoints must use HTTPS.", 422,
        )

    try:
        address = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        address = None

    if address is not None:
        address = unwrap_mapped(address)
        if is_metadata_ip(address):
            raise ProviderManagementError(
                "unsafe_endpoint", "Cloud metadata destinations are not allowed.", 422,
            )
        if address.is_loopback and not _local_endpoints_allowed():
            raise ProviderManagementError(
                "local_endpoint_disabled",
                "Local provider endpoints are disabled in hosted deployments.",
                422,
            )
        if is_ollama:
            if not address.is_loopback and not is_public_ip(address):
                raise ProviderManagementError(
                    "private_destination", "Private, reserved, and metadata destinations are not allowed.", 422,
                )
            if not address.is_loopback and parsed.scheme.casefold() != "https":
                raise ProviderManagementError(
                    "https_required", "Remote Ollama endpoints must use HTTPS.", 422,
                )
        if local_mode and not address.is_loopback:
            raise ProviderManagementError(
                "private_destination", "Local provider endpoints must use a loopback address.", 422,
            )
        if not local_mode and not is_ollama and not is_public_ip(address):
            raise ProviderManagementError(
                "private_destination", "Private, reserved, and metadata destinations are not allowed.", 422,
            )
    elif is_ollama:
        if host != "localhost" and parsed.scheme.casefold() != "https":
            raise ProviderManagementError(
                "https_required", "Remote Ollama endpoints must use HTTPS.", 422,
            )
    elif local_mode and host != "localhost":
        raise ProviderManagementError(
            "local_endpoint_host_not_allowed",
            "Local provider endpoints must use localhost or a loopback IP address.",
            422,
        )

    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ProviderManagementError(
            "invalid_endpoint", "The endpoint port is invalid.", 422,
        )
    return parsed, host, port, address, local_mode


def validate_endpoint_syntax(provider_id: str, endpoint_url: str | None) -> str | None:
    """Validate and normalize endpoint syntax without making a DNS/network request."""
    definition = get_provider(provider_id)
    if definition is None:
        raise ProviderManagementError(
            "unsupported_provider", "Select a provider from the supported catalog.", 422,
        )
    if definition.endpoint_requirement == "managed":
        if endpoint_url is not None:
            raise ProviderManagementError(
                "endpoint_not_allowed",
                "This provider uses its managed endpoint; custom URLs are not accepted.",
                422,
            )
        return None
    if endpoint_url is None:
        raise ProviderManagementError(
            "endpoint_required", "This provider requires an endpoint URL.", 422,
        )
    parsed, _host, _port, _address, _local = _parsed_endpoint(provider_id, endpoint_url)
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme.casefold(), parsed.netloc, path, "", ""))


def _destination_is_allowed(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
    local_mode: bool,
    provider_id: str,
) -> bool:
    normalized = unwrap_mapped(address)
    if is_metadata_ip(normalized):
        return False
    # Shared predicate (fresh-review M1): is_global alone admitted
    # NAT64 (64:ff9b::/96, embedded IPv4 attacker-chosen) and
    # site-local fec0::/10 destinations.
    if provider_id == "ollama":
        return (normalized.is_loopback and _local_endpoints_allowed()) or is_public_ip(normalized)
    if local_mode:
        return normalized.is_loopback and _local_endpoints_allowed()
    return is_public_ip(normalized)


# Audit Low (DNS limits): at most this many resolver threads may be
# outstanding process-wide. A timed-out caller abandons its daemon
# thread, but the thread keeps its slot until getaddrinfo returns,
# so repeated timeouts cannot accumulate unbounded threads; excess
# resolutions fail fast instead of queueing.
_DNS_RESOLUTION_SLOTS = threading.BoundedSemaphore(32)
# A hostname answer larger than this is truncated for validation:
# only the first address is ever pinned/connected to, and every
# processed address must still pass the destination policy.
_MAX_DNS_RESULTS = 128


def _getaddrinfo_with_deadline(host: str, port: int):
    """socket.getaddrinfo with a caller-side deadline (BE-40).

    getaddrinfo itself takes no timeout and can block on a wedged
    resolver far past the provider test budget. It runs on a daemon
    thread joined with a deadline; on timeout the caller fails with
    endpoint_dns_timeout while the abandoned thread finishes whenever
    the OS resolver returns. Outstanding threads are capped by
    _DNS_RESOLUTION_SLOTS (audit Low); a slot is held until the
    resolver actually returns, even after the caller times out.
    """
    timeout = min(5.0, float(settings.PROVIDER_TEST_TIMEOUT_SECONDS))
    outcome: dict = {}

    if not _DNS_RESOLUTION_SLOTS.acquire(blocking=False):
        raise ProviderManagementError(
            "endpoint_dns_timeout",
            "Endpoint DNS resolution is busy; retry shortly.", 422,
        )

    def _resolve() -> None:
        try:
            outcome["results"] = socket.getaddrinfo(
                host, port, type=socket.SOCK_STREAM,
            )[:_MAX_DNS_RESULTS]
        except BaseException as exc:  # re-raised on the caller thread
            outcome["error"] = exc
        finally:
            _DNS_RESOLUTION_SLOTS.release()

    thread = threading.Thread(
        target=_resolve, name="provider-dns-resolve", daemon=True,
    )
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise ProviderManagementError(
            "endpoint_dns_timeout",
            "Endpoint DNS resolution exceeded its timeout.", 422,
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("results") or []


def resolve_and_pin_endpoint(provider_id: str, endpoint_url: str) -> PinnedEndpoint:
    """Resolve once, reject unsafe answers, and return a numeric-IP endpoint.

    The HTTP client must use this numeric URL, preserve Host/SNI, disable proxy
    environment variables, and refuse redirects. This prevents a second DNS
    lookup (and DNS-rebinding bypass) between validation and connection.
    """
    parsed, host, port, literal_address, local_mode = _parsed_endpoint(
        provider_id, endpoint_url,
    )
    effective_port = port or (443 if parsed.scheme.casefold() == "https" else 80)

    if literal_address is not None:
        addresses = [literal_address]
    else:
        try:
            results = _getaddrinfo_with_deadline(host, effective_port)
        except ProviderManagementError:
            raise
        except (OSError, socket.gaierror):
            raise ProviderManagementError(
                "endpoint_dns_failed", "The endpoint hostname could not be resolved.", 422,
            ) from None
        addresses = []
        for result in results:
            try:
                resolved = ipaddress.ip_address(result[4][0].split("%", 1)[0])
                resolved = unwrap_mapped(resolved)
                addresses.append(resolved)
            except (ValueError, IndexError, TypeError):
                continue
        addresses = list(dict.fromkeys(addresses))
        if not addresses:
            raise ProviderManagementError(
                "endpoint_dns_failed", "The endpoint hostname has no usable IP address.", 422,
            )

    if any(
        not _destination_is_allowed(address, local_mode, provider_id)
        for address in addresses
    ):
        raise ProviderManagementError(
            "private_destination",
            "The endpoint resolves to a private, reserved, or metadata destination.",
            422,
        )

    pinned = addresses[0]
    rendered_ip = f"[{pinned}]" if pinned.version == 6 else str(pinned)
    default_port = 443 if parsed.scheme.casefold() == "https" else 80
    pinned_netloc = rendered_ip
    if effective_port != default_port:
        pinned_netloc += f":{effective_port}"
    pinned_url = urlunsplit((
        parsed.scheme.casefold(), pinned_netloc, parsed.path.rstrip("/"), "", "",
    ))

    original_host = f"[{host}]" if ":" in host else host
    host_header = original_host
    if effective_port != default_port:
        host_header += f":{effective_port}"
    try:
        ipaddress.ip_address(host)
        sni_hostname = None
    except ValueError:
        sni_hostname = host if parsed.scheme.casefold() == "https" else None

    return PinnedEndpoint(
        base_url=pinned_url,
        host_header=host_header,
        sni_hostname=sni_hostname,
        scheme=parsed.scheme.casefold(),
        pinned_ip=str(pinned),
    )


async def resolve_and_pin_endpoint_async(
    provider_id: str, endpoint_url: str,
) -> PinnedEndpoint:
    """Bound DNS work without blocking the API event loop."""
    timeout_seconds = min(5.0, float(settings.PROVIDER_TEST_TIMEOUT_SECONDS))
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                resolve_and_pin_endpoint,
                provider_id,
                endpoint_url,
            ),
            timeout=timeout_seconds,
        )
    except TimeoutError:
        raise ProviderManagementError(
            "endpoint_dns_timeout", "Endpoint DNS resolution exceeded its timeout.", 422,
        ) from None
