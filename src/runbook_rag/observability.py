"""Per-request tracing, JSON logs and Prometheus-format metrics, with no extra dependencies.

- Trace: a request id plus wall-clock duration of each pipeline stage (retrieve, generate, validate).
- JsonFormatter: one JSON object per log line, so logs can be queried (e.g. in Log Analytics / KQL).
- Metrics: in-process counters and histograms rendered in the Prometheus text format at /metrics.

Deliberately small. With a tracer (tracing.py) each stage is also an OpenTelemetry span; without one nothing changes.
Metrics live in one process; with several uvicorn workers, each worker reports its own numbers.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tracing import Tracing

REQUEST_ID_HEADER = "X-Request-ID"
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# Latency buckets in seconds: retrieval is ~ms, an LLM call is ~seconds.
DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


def new_request_id(incoming: str | None = None) -> str:
    """Reuse a caller's id for end-to-end correlation, but only if it is short and log-safe."""
    if incoming and _SAFE_ID.match(incoming):
        return incoming
    return uuid.uuid4().hex


class Trace:
    def __init__(self, request_id: str | None = None, tracing: Tracing | None = None):
        self.request_id = request_id or uuid.uuid4().hex
        self.tracing = tracing
        self.stages: dict[str, float] = {}  # stage -> milliseconds

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            with self.tracing.span(f"rag.{name}") if self.tracing else nullcontext():
                yield
        finally:
            self.stages[name] = round((time.perf_counter() - t0) * 1000, 3)

    def annotate(self, attributes: Mapping[str, object]) -> None:
        """Attributes for the exported span of the current stage or request. Never put question or answer text here."""
        if self.tracing:
            self.tracing.annotate(attributes)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        out.update(getattr(record, "fields", {}) or {})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure_json_logging(level: int = logging.INFO) -> None:
    logger = logging.getLogger("runbook_rag")
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)


def _escape(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(labels: tuple[tuple[str, str], ...], extra: str = "") -> str:
    parts = [f'{k}="{_escape(v)}"' for k, v in labels]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(round(x, 6))


class Metrics:
    def __init__(self, buckets: tuple[float, ...] = DEFAULT_BUCKETS):
        self.buckets = buckets
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._counters: dict[str, dict[tuple, float]] = {}
            self._hists: dict[str, dict[tuple, list]] = {}  # labels -> [bucket counts..., sum, count]

    def inc(self, name: str, value: float = 1, **labels: str) -> None:
        key = tuple(labels.items())
        with self._lock:
            series = self._counters.setdefault(name, {})
            series[key] = series.get(key, 0) + value

    def observe(self, name: str, value: float, **labels: str) -> None:
        key = tuple(labels.items())
        with self._lock:
            h = self._hists.setdefault(name, {}).setdefault(key, [0] * len(self.buckets) + [0.0, 0])
            for i, b in enumerate(self.buckets):
                if value <= b:
                    h[i] += 1
            h[-2] += value
            h[-1] += 1

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name, series in sorted(self._counters.items()):
                lines.append(f"# TYPE {name} counter")
                lines += [f"{name}{_labels(k)} {_num(v)}" for k, v in series.items()]
            for name, series in sorted(self._hists.items()):
                lines.append(f"# TYPE {name} histogram")
                for k, h in series.items():
                    for i, b in enumerate(self.buckets):
                        le = f'le="{b}"'
                        lines.append(f"{name}_bucket{_labels(k, le)} {h[i]}")
                    inf = 'le="+Inf"'
                    lines.append(f"{name}_bucket{_labels(k, inf)} {h[-1]}")
                    lines.append(f"{name}_sum{_labels(k)} {_num(h[-2])}")
                    lines.append(f"{name}_count{_labels(k)} {h[-1]}")
        return "\n".join(lines) + "\n"
