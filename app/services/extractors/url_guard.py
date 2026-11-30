"""Locked URL fetch guard (architecture §13; roadmap 3.3).

Security invariants (locked):
- ``http`` / ``https`` schemes ONLY;
- block private / loopback / link-local / reserved / multicast / unspecified
  IP addresses AFTER DNS resolution AND on EVERY redirect hop (SSRF defense);
- enforce max redirects, timeout, and max response body size (streaming read,
  never buffering unbounded responses);
- dedupe key ``(normalized_url, content_sha256)``; record ``retrieved_at``.
"""

from __future__ import annotations

import hashlib
import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from app.models.base import utc_now_iso
from app.services.extractors.base import ExtractionError

ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
MAX_REDIRECTS: int = 5
FETCH_TIMEOUT_SECONDS: float = 15.0
MAX_BODY_BYTES: int = 10 * 1024 * 1024  # 10 MiB
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_USER_AGENT = "LocalBachelor/0.1"

ResolverFn = Callable[[str, int], list[str]]


class UrlGuardError(ExtractionError):
    """Raised when a URL violates the locked fetch guard or fetch fails."""


@dataclass(frozen=True)
class FetchedUrl:
    """Result of a guarded HTTP(S) fetch."""

    url: str
    final_url: str
    status_code: int
    content_type: str
    body: bytes
    content_sha256: str
    retrieved_at: str


def is_blocked_ip(ip_str: str) -> bool:
    """Return True if ``ip_str`` is non-global (private, loopback, link-local, etc.)."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True

    # Unwrap IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1 or ::ffff:10.0.0.1).
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        if is_blocked_ip(str(addr.ipv4_mapped)):
            return True

    return (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def default_dns_resolver(hostname: str, port: int) -> list[str]:
    """Resolve ``hostname`` via the system resolver and return all IP strings."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise UrlGuardError("dns_error", f"DNS resolution failed for {hostname!r}: {exc}") from exc
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            ip = str(sockaddr[0])
            if ip not in ips:
                ips.append(ip)
    return ips


def normalize_url_for_dedupe(url: str) -> str:
    """Canonicalize URL for deduplication (lowercase scheme/host, strip fragment)."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    if ":" in host:  # IPv6 literal
        netloc = f"[{host}]" if (port is None or default_port) else f"[{host}]:{port}"
    else:
        netloc = host if (port is None or default_port) else f"{host}:{port}"
    path = parts.path or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def url_dedupe_key(url: str, content_sha256: str) -> tuple[str, str]:
    """Locked URL deduplication key: ``(normalized_url, content_sha256)``."""
    return (normalize_url_for_dedupe(url), content_sha256)


def validate_url_and_resolve(
    url: str,
    *,
    resolver: ResolverFn = default_dns_resolver,
) -> tuple[str, list[str]]:
    """Validate URL scheme/host and ensure ALL resolved IPs are globally routable."""
    cleaned = url.strip()
    if not cleaned:
        raise UrlGuardError("invalid_url", "URL is required")

    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UrlGuardError(
            "blocked_scheme", f"Unsupported URL scheme {scheme!r}; only http/https allowed"
        )

    hostname = parts.hostname
    if not hostname:
        raise UrlGuardError("invalid_url", "URL must include a hostname")

    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise UrlGuardError("invalid_url", f"Invalid port in URL: {exc}") from exc

    # Literal IP check before DNS resolution (still runs through the same policy).
    try:
        ipaddress.ip_address(hostname)
        ips = [hostname]
    except ValueError:
        ips = resolver(hostname, port)

    if not ips:
        raise UrlGuardError("dns_error", f"No IP addresses resolved for {hostname!r}")

    for ip in ips:
        if is_blocked_ip(ip):
            raise UrlGuardError(
                "blocked_ip",
                f"Blocked non-public IP address {ip} resolved for {hostname!r}",
            )

    return cleaned, ips


def fetch_url_guarded(
    url: str,
    *,
    max_redirects: int = MAX_REDIRECTS,
    timeout: float = FETCH_TIMEOUT_SECONDS,
    max_bytes: int = MAX_BODY_BYTES,
    resolver: ResolverFn = default_dns_resolver,
    transport: httpx.BaseTransport | None = None,
) -> FetchedUrl:
    """Fetch ``url`` enforcing scheme, post-DNS IP check on every hop, redirects, and size."""
    if max_redirects < 0:
        raise ValueError("max_redirects must be >= 0")
    if max_bytes < 1:
        raise ValueError("max_bytes must be >= 1")

    current_url = url.strip()
    headers = {"User-Agent": _USER_AGENT, "Accept": "*/*"}

    with httpx.Client(
        follow_redirects=False,
        timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
        transport=transport,
    ) as client:
        for hop in range(max_redirects + 1):
            validated_url, _ips = validate_url_and_resolve(current_url, resolver=resolver)
            try:
                with client.stream("GET", validated_url, headers=headers) as response:
                    status = response.status_code
                    if status in _REDIRECT_STATUSES:
                        location = response.headers.get("location")
                        if not location:
                            raise UrlGuardError(
                                "fetch_error",
                                f"HTTP {status} redirect missing Location header",
                            )
                        if hop >= max_redirects:
                            raise UrlGuardError(
                                "too_many_redirects",
                                f"Exceeded maximum redirects ({max_redirects})",
                            )
                        current_url = urljoin(validated_url, location.strip())
                        continue

                    if status >= 400:
                        raise UrlGuardError("http_error", f"Remote server returned HTTP {status}")

                    content_len_raw = response.headers.get("content-length")
                    if content_len_raw is not None:
                        try:
                            if int(content_len_raw) > max_bytes:
                                raise UrlGuardError(
                                    "too_large",
                                    f"Response exceeds max allowed size ({max_bytes} bytes)",
                                )
                        except ValueError:
                            pass

                    buf = bytearray()
                    for chunk in response.iter_bytes():
                        buf.extend(chunk)
                        if len(buf) > max_bytes:
                            raise UrlGuardError(
                                "too_large",
                                f"Response exceeded max allowed size ({max_bytes} bytes)",
                            )

                    body = bytes(buf)
                    content_type = response.headers.get("content-type", "")
                    sha256 = hashlib.sha256(body).hexdigest()
                    return FetchedUrl(
                        url=url.strip(),
                        final_url=validated_url,
                        status_code=status,
                        content_type=content_type,
                        body=body,
                        content_sha256=sha256,
                        retrieved_at=utc_now_iso(),
                    )
            except UrlGuardError:
                raise
            except httpx.TimeoutException as exc:
                raise UrlGuardError("timeout", f"URL fetch timed out: {exc}") from exc
            except httpx.HTTPError as exc:
                raise UrlGuardError("fetch_error", f"URL fetch failed: {exc}") from exc

    raise UrlGuardError("too_many_redirects", f"Exceeded maximum redirects ({max_redirects})")


def is_allowed_content_type(content_type: str) -> bool:
    """Return True for content types our v1 extractors can parse."""
    base = content_type.split(";", 1)[0].strip().lower()
    if not base:
        return True
    allowed: set[str] = {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "text/markdown",
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    }
    return base in allowed


__all__ = [
    "ALLOWED_SCHEMES",
    "FETCH_TIMEOUT_SECONDS",
    "MAX_BODY_BYTES",
    "MAX_REDIRECTS",
    "FetchedUrl",
    "ResolverFn",
    "UrlGuardError",
    "default_dns_resolver",
    "fetch_url_guarded",
    "is_allowed_content_type",
    "is_blocked_ip",
    "normalize_url_for_dedupe",
    "url_dedupe_key",
    "validate_url_and_resolve",
]

# Keep Any imported for type-checking extensions without ruff complaints.
_TYPE_ANCHOR: Any = None
