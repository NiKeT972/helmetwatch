"""Optional e-mail alerts for confirmed violations, with a cool-down.

Off unless ``ALERTS_ENABLED=1``. Settings come only from environment variables / ``.env`` (never from the
repo). For Gmail use an App Password, not the account password. Sending happens on a background thread so
a slow mail server never stalls the video, and failures are logged instead of raised.

Cool-down: at most one e-mail per camera + worker track ID every ``ALERT_COOLDOWN_SECONDS``, plus a
limit of 10 e-mails per camera within one cool-down period, so a busy camera cannot flood an inbox.
"""

from __future__ import annotations

import logging
import os
import smtplib
import ssl
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from email.message import EmailMessage
from pathlib import Path

log = logging.getLogger("helmetwatch.alerts")

MAX_PER_CAMERA_IN_COOLDOWN = 10


@dataclass
class AlertSettings:
    enabled: bool = False
    host: str = "smtp.gmail.com"
    port: int = 587
    user: str = ""
    password: str = field(default="", repr=False)  # never printed
    to: list[str] = field(default_factory=list)
    cooldown_seconds: float = 300.0

    @classmethod
    def from_env(cls) -> "AlertSettings":
        from helmetwatch.config import Runtime
        Runtime.from_env()  # loads .env
        e = os.environ.get
        try:
            port, cooldown = int(e("SMTP_PORT", "587") or 587), float(e("ALERT_COOLDOWN_SECONDS", "300") or 300)
        except ValueError:
            port, cooldown = 587, 300.0
        return cls(enabled=e("ALERTS_ENABLED", "0").strip().lower() in {"1", "true", "yes", "on"},
                   host=e("SMTP_HOST", "smtp.gmail.com").strip(), port=port, user=e("SMTP_USER", "").strip(),
                   password=e("SMTP_PASSWORD", "").replace(" ", ""),
                   to=[a.strip() for a in e("ALERT_TO", "").split(",") if a.strip()], cooldown_seconds=cooldown)

    @property
    def problem(self) -> str | None:
        """Why alerts cannot be sent, or None when they can."""
        if not self.enabled:
            return "alerts are off (ALERTS_ENABLED=0)"
        missing = [n for n, v in (("SMTP_USER", self.user), ("SMTP_PASSWORD", self.password), ("ALERT_TO", self.to)) if not v]
        return f"alerts are on but {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} empty" if missing else None


def build_message(s: AlertSettings, camera: str, track_id: int, row: dict, snapshot: Path | None) -> EmailMessage:
    m = EmailMessage()
    m["Subject"] = f"[HelmetWatch] No helmet - {camera}, worker #{track_id}"
    m["From"], m["To"] = s.user, ", ".join(s.to)
    m.set_content(
        f"HelmetWatch confirmed a worker without a safety helmet.\n\n"
        f"Camera:  {camera}\nSource:  {row.get('source')}\nTime:    {row.get('ts')}\n"
        f"Worker:  #{track_id} (tracking ID within this video / session)\n"
        f"Lasted:  {row.get('seconds')} s without a helmet before this alert\n\n"
        f"The annotated snapshot is attached. Please check the scene: this is an automatic decision aid.\n"
        f"Further alerts for this worker are paused for {s.cooldown_seconds:.0f} s.\n")
    if snapshot and Path(snapshot).exists():
        m.add_attachment(Path(snapshot).read_bytes(), maintype="image", subtype="jpeg", filename=Path(snapshot).name)
    return m


def smtp_send(s: AlertSettings, msg: EmailMessage) -> None:
    ctx = ssl.create_default_context()
    if s.port == 465:
        with smtplib.SMTP_SSL(s.host, s.port, context=ctx, timeout=20) as srv:
            srv.login(s.user, s.password)
            srv.send_message(msg)
    else:
        with smtplib.SMTP(s.host, s.port, timeout=20) as srv:
            srv.starttls(context=ctx)
            srv.login(s.user, s.password)
            srv.send_message(msg)


class Alerter:
    def __init__(self, settings: AlertSettings | None = None, sender: Callable | None = None,
                 clock: Callable[[], float] = time.monotonic, background: bool = True):
        self.s = settings or AlertSettings.from_env()
        self.sender = sender or smtp_send
        self.clock, self.background = clock, background
        self._last: dict[tuple[str, int], float] = {}
        self._camera_times: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self.sent, self.failed = 0, 0

    @property
    def active(self) -> bool:
        return self.s.problem is None

    def notify(self, camera: str, track_id: int, row: dict, snapshot: Path | None = None) -> str:
        """Send (or skip) an alert; returns a short status for the event table."""
        if not self.active:
            return "off"
        now = self.clock()
        with self._lock:
            last = self._last.get((camera, track_id))
            if last is not None and now - last < self.s.cooldown_seconds:
                return "cool-down"
            recent = [t for t in self._camera_times.get(camera, []) if now - t < self.s.cooldown_seconds]
            if len(recent) >= MAX_PER_CAMERA_IN_COOLDOWN:
                return "cool-down (camera)"
            self._last[(camera, track_id)] = now
            self._camera_times[camera] = recent + [now]
        msg = build_message(self.s, camera, track_id, row, snapshot)
        if self.background:
            threading.Thread(target=self._send, args=(msg,), daemon=True).start()
            return "sending"
        return "sent" if self._send(msg) else "failed"

    def _send(self, msg: EmailMessage) -> bool:
        try:
            self.sender(self.s, msg)
            self.sent += 1
            return True
        except Exception as e:  # wrong password, no network: log it, keep monitoring
            self.failed += 1
            log.warning("alert e-mail not sent: %s", e)
            return False
