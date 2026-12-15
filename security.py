"""Small, dependency-free security helpers for the roll-call server."""
import time
from collections import deque


class RateLimiter:
    """In-process sliding-window limiter.

    Keys are caller-defined, for example ``ip:127.0.0.1`` or ``matric:ABC``.
    Nothing here trusts proxy headers.
    """

    def __init__(self):
        self._events = {}

    def allow(self, key, limit, window=60.0, now=None):
        current = time.monotonic() if now is None else now
        events = self._events.setdefault(key, deque())
        cutoff = current - window
        while events and events[0] <= cutoff:
            events.popleft()
        if len(events) >= limit:
            return False
        events.append(current)
        return True

    def reset(self):
        self._events.clear()


def client_ip(request):
    return request.client.host if request.client else "unknown"


SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "media-src 'self' blob:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'none'; "
        "form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
}
