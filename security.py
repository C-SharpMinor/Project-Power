"""Small, dependency-free security helpers for the roll-call server."""
import ipaddress
import os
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


def parse_networks(raw, variable=""):
    networks = []
    for part in raw.split(","):
        value = part.strip()
        if not value:
            continue
        try:
            networks.append(ipaddress.ip_network(value, strict=False))
        except ValueError as exc:
            label = f" in {variable}" if variable else ""
            raise ValueError(f"Invalid IP range{label}: {value}") from exc
    return tuple(networks)


def _in_networks(host, networks):
    if not networks or not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return any(
        address.version == network.version and address in network
        for network in networks
    )


class NetworkPolicy:
    """Server-side source-address rules for the app and admin routes."""

    def __init__(self, client_networks=(), staff_networks=()):
        self.client_networks = tuple(client_networks)
        self.staff_networks = tuple(staff_networks)

    @classmethod
    def from_env(cls):
        return cls(
            client_networks=parse_networks(
                os.getenv("ALLOWED_CLIENT_NETWORKS", ""),
                "ALLOWED_CLIENT_NETWORKS",
            ),
            staff_networks=parse_networks(
                os.getenv("ALLOWED_STAFF_NETWORKS", ""),
                "ALLOWED_STAFF_NETWORKS",
            ),
        )

    def allows_client(self, host):
        if not self.client_networks:
            return True
        return _in_networks(host, self.client_networks) or _in_networks(
            host, self.staff_networks
        )

    def allows_admin(self, host):
        if self.staff_networks and not _in_networks(host, self.staff_networks):
            return False
        return self.allows_client(host)


def is_admin_path(path):
    return (
        path in {"/admin", "/static/admin.html", "/api/attendance.csv", "/api/admin"}
        or path.startswith("/admin/")
        or path.startswith("/api/admin/")
    )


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
