"""Request checks shared by the dashboard and the HTTP MCP transport.

Binding to localhost is not protection by itself: every web page the user
visits can send requests to localhost. Two checks close that door, and neither
needs configuration on a normal install:

* **Host** — a page that rebinds its own domain name to 127.0.0.1 still sends
  that name in ``Host``. Only loopback names, IP literals, the configured
  host, and ``AMNIS_ALLOWED_HOSTS`` are answered.
* **Origin** — browsers attach it to cross-site requests; it must match the
  host being addressed.

A token (``AMNIS_API_TOKEN``) additionally protects against other machines and
other local users.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import re
import socket
from collections.abc import Callable, Iterable
from urllib.parse import urlsplit

from ..config import config

_LOOPBACK_NAMES = {"localhost", "localhost.localdomain"}


def is_loopback(host: str) -> bool:
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_bind(host: str, insecure: bool = False) -> None:
    """Refuse to expose personal memory to the network without a token."""
    if not is_loopback(host) and not config.api_token and not insecure:
        raise ValueError(
            f"Refusing to listen on {host} without a token: anyone who can reach this machine could read "
            "and change your memories. Set AMNIS_API_TOKEN, or pass --insecure if something else protects it."
        )


def serve(app, host: str, port: int, announce: Callable[[str], None] | None = None) -> None:
    """Run ``app`` until stopped. A port that is taken is an ``OSError``, before anything starts."""
    import uvicorn

    if not 0 <= port <= 65535:  # the resolver would quietly use the remainder
        raise ValueError(f"port must be between 0 and 65535, not {port}")
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
        # "localhost" may list ::1 first, which not every client tries.
        family, _, _, _, address = min(found, key=lambda entry: entry[0] != socket.AF_INET)
        listener = socket.socket(family)
        if os.name == "posix":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(address)
    except OSError as exc:
        raise OSError(f"cannot listen on {host} port {port}: {exc.strerror or exc}") from exc
    if announce:
        shown = f"[{host}]" if ":" in host else host
        announce(f"http://{shown}:{listener.getsockname()[1]}")
    uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])


def _hostname(netloc: str) -> str:
    try:
        return (urlsplit(f"//{netloc}").hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _listed_hosts() -> set[str]:
    """``AMNIS_ALLOWED_HOSTS`` without ports, schemes, or paths someone may have pasted along."""
    return {_hostname(re.sub(r"^\w+://", "", h.strip()).split("/")[0]) for h in config.allowed_hosts} - {""}


def host_allowed(header: str) -> bool:
    name = _hostname(header)
    if not name:
        return False
    if name in _LOOPBACK_NAMES or name == config.host.lower():
        return True
    if name in _listed_hosts():
        return True
    try:
        ipaddress.ip_address(name)  # rebinding needs a name; a literal address is genuine
        return True
    except ValueError:
        return False


def _same_origin(origin: str, host: str) -> bool:
    if origin == "null":
        return False
    netloc = urlsplit(origin).netloc.lower()
    # Behind a proxy that rewrites Host, the browser still names the public one.
    return netloc == host.lower() or _hostname(netloc) in _listed_hosts()


def token_matches(headers: dict[str, str]) -> bool:
    if config.api_token is None:
        return True
    given = headers.get("x-amnis-token", "")
    scheme, _, credentials = headers.get("authorization", "").partition(" ")
    if not given and scheme.lower() == "bearer":
        given = credentials.strip()
    return hmac.compare_digest(given.encode(), config.api_token.get_secret_value().encode())


class Guard:
    """ASGI middleware applying the checks above to every request."""

    def __init__(self, app, public_paths: Iterable[str] = (), public_prefix: str | None = None) -> None:
        self.app = app
        self.public_paths = frozenset(public_paths)
        self.public_prefix = public_prefix

    def _is_public(self, path: str) -> bool:
        return path in self.public_paths or bool(self.public_prefix and path.startswith(self.public_prefix))

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "")
        origin = headers.get("origin")
        if not host_allowed(host):
            await _refuse(
                send, 421, f"Host {_hostname(host) or host!r} is not allowed. Add it to AMNIS_ALLOWED_HOSTS."
            )
        elif origin and not _same_origin(origin, host):
            await _refuse(send, 403, "Cross-origin requests are not allowed.")
        elif not self._is_public(scope["path"]) and not token_matches(headers):
            await _refuse(send, 401, "Invalid or missing X-Amnis-Token")
        else:
            await self.app(scope, receive, send)


async def _refuse(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": body})
