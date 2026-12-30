"""Loopback transport and per-process credentials for the Control Room."""

from __future__ import annotations

from http.cookies import CookieError, SimpleCookie
import json
import math
import secrets
from urllib.parse import unquote, urlsplit


class RequestError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def loopback(host: str) -> str:
    if host == "localhost":
        return "127.0.0.1"
    if host not in ("127.0.0.1", "::1"):
        raise ValueError("Use 127.0.0.1, localhost or ::1 for the local dashboard")
    return host


class Session:
    def __init__(self, host: str, port: int):
        self.authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        self.origin = f"http://{self.authority}"
        self.secret = secrets.token_urlsafe(32)
        self.cookie_name = f"puretd_{port}"
        self._cookie = secrets.token_urlsafe(32)

    @property
    def launch_url(self) -> str:
        return f"{self.origin}/#session={self.secret}"

    def cookie(self) -> str:
        return f"{self.cookie_name}={self._cookie}; Path=/api/; HttpOnly; SameSite=Strict"

    def authorize(self, method, target, headers):
        # Trust only the endpoint actually bound, never a name supplied by the client.
        if headers.get_all("Host") != [self.authority]:
            raise RequestError(403, "Unexpected Host")
        if "Origin" in headers and headers.get_all("Origin") != [self.origin]:
            raise RequestError(403, "Unexpected Origin")
        if headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin"):
            raise RequestError(403, "Cross-origin request rejected")
        if not target.startswith("/") or target.startswith("//") or "\\" in target:
            raise RequestError(400, "Invalid request target")
        path = unquote(urlsplit(target).path, errors="strict")
        if any(ord(c) < 32 for c in path) or "\\" in path:
            raise RequestError(400, "Invalid request path")
        if "Transfer-Encoding" in headers or len(headers.get_all("Content-Length", [])) > 1:
            raise RequestError(400, "Invalid request framing")
        if method == "GET":
            if headers.get("Content-Length", "0") != "0":
                raise RequestError(400, "Unexpected request body")
            if not path.startswith("/api/") or path == "/api/health":
                return path

        auth = headers.get_all("Authorization", [])
        if auth:
            if len(auth) == 1 and secrets.compare_digest(auth[0].encode(), f"Bearer {self.secret}".encode()):
                return path
        elif not (method == "POST" and path == "/api/session"):
            cookies = SimpleCookie()
            try:
                cookies.load(headers.get("Cookie", ""))
            except CookieError:
                pass
            token = cookies.get(self.cookie_name)
            if token and secrets.compare_digest(token.value.encode(), self._cookie.encode()):
                if method == "POST" and "Origin" not in headers:
                    raise RequestError(403, "Missing Origin")
                return path
        raise RequestError(401, "Open the current dashboard launch link")


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite number")
    return number


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def read_body(headers, stream):
    if len(headers.get_all("Content-Type", [])) != 1 or headers.get_content_type() != "application/json":
        raise RequestError(415, "Expected application/json")
    raw = headers.get("Content-Length", "")
    if not raw.isascii() or not raw.isdecimal():
        raise RequestError(400, "Invalid Content-Length")
    if len(raw) > 10 or int(raw) > 2 * 1024 * 1024:
        raise RequestError(413, "Request body exceeds 2 MB limit")
    data = stream.read(int(raw))
    if len(data) != int(raw):
        raise RequestError(400, "Incomplete request body")
    try:
        body = json.loads(data.decode("utf-8"), parse_constant=_number, parse_float=_number,
                          object_pairs_hook=_object)
    except (ValueError, RecursionError) as exc:
        raise RequestError(400, "Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise RequestError(400, "Expected JSON object body")
    return body
