"""Small, dependency-free security helpers for the roll-call server."""
import datetime as dt
import ipaddress
import os
import time
from collections import deque
from zoneinfo import ZoneInfo

def load_env_file(path):
    """Load simple KEY=VALUE pairs from a .env file without overriding os.environ."""
    if not path or not os.path.isfile(path):
        return False
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
    return True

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

def _normalize_ip(host):
    if not host:
        return None
    try:
        address = ipaddress.ip_address(host.strip())
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address

def _in_networks(host, networks):
    if not networks or not host:
        return False
    address = _normalize_ip(host)
    if address is None:
        return False
    return any(
        address.version == network.version and address in network
        for network in networks
    )


def client_ip(request, trusted_proxies=()):
    """Return the client IP, consulting X-Forwarded-For ONLY from trusted proxies."""
    direct = request.client.host if request.client else "unknown"
    if not trusted_proxies or not _in_networks(direct, trusted_proxies):
        return direct

    forwarded = request.headers.get("x-forwarded-for", "")
    hops = []
    for part in forwarded.split(","):
        addr = _normalize_ip(part)
        if addr is not None:
            hops.append(str(addr))
    if not hops:
        return direct

    # Walk right-to-left (closest to server first) and stop at the first non-proxy hop
    for hop in reversed(hops):
        if not _in_networks(hop, trusted_proxies):
            return hop
    return hops[0]

class NetworkPolicy:
    """Server-side source-address rules for the app and admin routes."""

    def __init__(self, client_networks=(), staff_networks=(), trusted_proxies=()):
        self.client_networks = tuple(client_networks)
        self.staff_networks = tuple(staff_networks)
        self.trusted_proxies = tuple(trusted_proxies)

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
            trusted_proxies=parse_networks(
                os.getenv("TRUSTED_PROXY_NETWORKS", ""),
                "TRUSTED_PROXY_NETWORKS",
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

    def summary(self):
        return {
            "client_networks": [str(n) for n in self.client_networks],
            "staff_networks": [str(n) for n in self.staff_networks],
            "trusted_proxies": [str(n) for n in self.trusted_proxies],
        }


def load_timezone(name="Africa/Lagos"):
    clean = (name or "Africa/Lagos").strip()
    try:
        return ZoneInfo(clean)
    except Exception:
        if clean in {"Africa/Lagos", "WAT"}:
            return dt.timezone(dt.timedelta(hours=1), name="WAT")
        if clean.upper() == "UTC":
            return dt.timezone.utc
        if clean and clean[0] in "+-":
            sign = 1 if clean[0] == "+" else -1
            parts = clean[1:].split(":")
            if len(parts) in {1, 2} and all(p.isdigit() for p in parts):
                hours = int(parts[0])
                minutes = int(parts[1]) if len(parts) == 2 else 0
                return dt.timezone(dt.timedelta(minutes=sign * (hours * 60 + minutes)))
        raise ValueError(
            f"Unknown APP_TIMEZONE '{clean}'. Install 'tzdata' or use an offset like +01:00."
        )


def _parse_clock(value, variable):
    try:
        return dt.time.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid time in {variable} (expected HH:MM): {value}") from exc


class CurfewWindow:
    """Enforces daily curfew hours and computes a consistent roll-call night date."""

    def __init__(self, start="", end="", timezone="Africa/Lagos"):
        self.tz_name = (timezone or "Africa/Lagos").strip()
        self.tz = load_timezone(self.tz_name)
        s = (start or "").strip()
        e = (end or "").strip()
        if bool(s) != bool(e):
            raise ValueError("Set both CURFEW_START and CURFEW_END, or leave both empty.")
        self.start = _parse_clock(s, "CURFEW_START") if s else None
        self.end = _parse_clock(e, "CURFEW_END") if e else None

    @classmethod
    def from_env(cls):
        return cls(
            start=os.getenv("CURFEW_START", ""),
            end=os.getenv("CURFEW_END", ""),
            timezone=os.getenv("APP_TIMEZONE", "Africa/Lagos"),
        )

    @property
    def enabled(self):
        return self.start is not None and self.end is not None

    @property
    def label(self):
        if not self.enabled:
            return "unrestricted"
        return f"{self.start.strftime('%H:%M')}–{self.end.strftime('%H:%M')} ({self.tz_name})"

    def now(self):
        return dt.datetime.now(self.tz)

    def is_open(self, current=None):
        if not self.enabled:
            return True
        now_dt = current if current is not None else self.now()
        t = now_dt.time().replace(tzinfo=None)
        if self.start <= self.end:
            return self.start <= t <= self.end
        return t >= self.start or t <= self.end

    def rollcall_day(self, current=None):
        now_dt = current if current is not None else self.now()
        day = now_dt.date()
        # Overnight window (e.g. 22:00-00:30): times after midnight belong to the previous evening
        if self.enabled and self.start > self.end:
            if now_dt.time().replace(tzinfo=None) <= self.end:
                day = day - dt.timedelta(days=1)
        return day.isoformat()


def is_admin_path(path):
    return (
        path in {"/admin", "/static/admin.html", "/api/attendance.csv", "/api/admin", "/api/register",}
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
