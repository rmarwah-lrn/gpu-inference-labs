from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Deque, Optional

import httpx
import modal
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

APP_NAME = "relay-serve"
RELAYSERVE_PORT = 8080
RELAYSERVE_ROOT = f"http://127.0.0.1:{RELAYSERVE_PORT}"

BACKEND_URL = os.environ.get("RELAYSERVE_BACKENDS", "")

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("relayserve==1.1", "fastapi>=0.110,<1", "httpx>=0.27,<1")
    .env(
        {
            "RELAYSERVE_PORT": str(RELAYSERVE_PORT),
            "RELAYSERVE_BACKENDS": BACKEND_URL,
            "RELAYSERVE_MODEL_ID": "relay-gguf",
            "RELAYSERVE_BATCH_SIZE": "4",
            "RELAYSERVE_BATCH_WAIT_MS": "10",
        }
    )
)

RELAY_PROC: Optional[subprocess.Popen[bytes]] = None
RELAY_LOCK = threading.Lock()


@dataclass
class RequestRecord:
    request_id: str
    total_ms: float
    ttft_ms: Optional[float]
    queue_ms: Optional[float]
    stream: bool
    tokens_per_sec: float
    batch_size: Optional[int] = None
    error: Optional[str] = None


@dataclass
class ServerMetrics:
    active_requests: int = 0
    total_requests: int = 0
    total_errors: int = 0
    recent: Deque[RequestRecord] = field(default_factory=lambda: deque(maxlen=200))

    def snapshot(self) -> dict[str, Any]:
        records = list(self.recent)
        ok = [r for r in records if r.error is None]
        ttfts = [r.ttft_ms for r in ok if r.ttft_ms is not None]
        queues = [r.queue_ms for r in ok if r.queue_ms is not None]
        totals = [r.total_ms for r in ok]
        tps = [r.tokens_per_sec for r in ok if r.tokens_per_sec > 0]
        batches = [r.batch_size for r in ok if r.batch_size is not None]
        return {
            "active_requests": self.active_requests,
            "queue_depth": self.active_requests,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "recent_count": len(records),
            "avg_ttft_ms": _mean(ttfts),
            "p95_ttft_ms": _percentile(ttfts, 95),
            "avg_queue_ms": _mean(queues),
            "p95_queue_ms": _percentile(queues, 95),
            "avg_total_ms": _mean(totals),
            "p95_total_ms": _percentile(totals, 95),
            "avg_tokens_per_sec": _mean(tps),
            "recent_batch_size": batches[-1] if batches else None,
        }


METRICS = ServerMetrics()
METRICS_LOCK = threading.Lock()
QUEUE_RE = re.compile(r"Queue:\s*([0-9.]+)\s*ms", re.IGNORECASE)
TTFT_RE = re.compile(r"TTFT:\s*([0-9.]+)\s*ms", re.IGNORECASE)
BATCH_RE = re.compile(r"Batch:\s*(\d+)", re.IGNORECASE)


def _mean(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _percentile(values: list[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(len(ordered) * pct / 100))
    return ordered[idx]


def _backend_urls() -> list[str]:
    raw = os.environ.get("RELAYSERVE_BACKENDS", BACKEND_URL)
    if not raw:
        return []
    urls = [part.strip().rstrip("/") for part in re.split(r"[,\s]+", raw) if part.strip()]
    return [url for url in urls if url]


async def _fetch_backend_metrics() -> dict[str, Any]:
    urls = _backend_urls()
    if not urls:
        return {"available": False, "reason": "no backends configured"}

    async with httpx.AsyncClient(timeout=5.0) as client:
        for url in urls:
            base = url[:-3] if url.endswith("/v1") else url
            candidates = [f"{base}/metrics", f"{base}/health"]
            for candidate in candidates:
                try:
                    resp = await client.get(candidate)
                    if resp.status_code >= 400:
                        continue
                    body = resp.json()
                    if isinstance(body, dict):
                        return {
                            "available": True,
                            "source": candidate,
                            "url": url,
                            "metrics": body,
                        }
                except Exception:
                    continue

    return {"available": False, "reason": "backend metrics unavailable"}


def _launch_relayserve() -> None:
    global RELAY_PROC
    with RELAY_LOCK:
        if RELAY_PROC and RELAY_PROC.poll() is None:
            return

        print(
            f"Starting relayserve on :{RELAYSERVE_PORT} with backends={BACKEND_URL or 'unset'}",
            flush=True,
        )
        RELAY_PROC = subprocess.Popen(
            ["relayserve"],
            env=os.environ.copy(),
            stdout=None,
            stderr=None,
        )


async def _upstream_ready() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{RELAYSERVE_ROOT}/healthz")
            return resp.status_code < 500
    except Exception:
        return False


def _log_record(record: RequestRecord) -> None:
    ttft = "n/a" if record.ttft_ms is None else f"{record.ttft_ms:.1f}"
    queue = "n/a" if record.queue_ms is None else f"{record.queue_ms:.1f}"
    batch = "n/a" if record.batch_size is None else str(record.batch_size)
    err = f" error={record.error}" if record.error else ""
    print(
        f"[relay-serve] {record.request_id} stream={record.stream} "
        f"queue_ms={queue} ttft_ms={ttft} total_ms={record.total_ms:.1f} "
        f"tok/s={record.tokens_per_sec:.1f} batch={batch}{err}",
        flush=True,
    )


def _parse_body_metrics(content: bytes, content_type: str) -> tuple[Optional[float], Optional[float], Optional[int]]:
    queue_ms = None
    ttft_ms = None
    batch_size = None
    text = content.decode(errors="replace")

    if content_type.startswith("application/json"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                timings = parsed.get("timings")
                if isinstance(timings, dict):
                    if timings.get("queue_ms") is not None:
                        queue_ms = float(timings["queue_ms"])
                    if timings.get("ttft_ms") is not None:
                        ttft_ms = float(timings["ttft_ms"])
                    if timings.get("predicted_ms") is not None and ttft_ms is None:
                        ttft_ms = float(timings["predicted_ms"])
                    if timings.get("batch_size") is not None:
                        batch_size = int(timings["batch_size"])
        except Exception:
            pass

    if queue_ms is None:
        match = QUEUE_RE.search(text)
        if match:
            queue_ms = float(match.group(1))
    if ttft_ms is None:
        match = TTFT_RE.search(text)
        if match:
            ttft_ms = float(match.group(1))
    if batch_size is None:
        match = BATCH_RE.search(text)
        if match:
            batch_size = int(match.group(1))

    return queue_ms, ttft_ms, batch_size


async def _proxy(request: Request):
    if RELAY_PROC is None or RELAY_PROC.poll() is not None:
        _launch_relayserve()
    while not await _upstream_ready():
        await asyncio.sleep(0.5)

    request_id = request.headers.get("X-Request-ID") or f"chatcmpl-{uuid.uuid4().hex[:12]}"
    body = await request.body()
    target_url = f"{RELAYSERVE_ROOT}{request.url.path}"
    headers = dict(request.headers)
    headers.pop("host", None)
    payload = None
    if request.headers.get("content-type", "").startswith("application/json") and body:
        try:
            payload = await request.json()
        except Exception:
            payload = None

    started = time.perf_counter()
    with METRICS_LOCK:
        METRICS.active_requests += 1
        METRICS.total_requests += 1

    client = httpx.AsyncClient(timeout=None)
    try:
        upstream = await client.send(
            client.build_request(
                request.method,
                target_url,
                content=body,
                headers=headers,
                params=dict(request.query_params),
            ),
            stream=True,
        )
    except Exception as exc:
        total_ms = (time.perf_counter() - started) * 1000
        record = RequestRecord(
            request_id=request_id,
            total_ms=total_ms,
            ttft_ms=None,
            queue_ms=None,
            stream=request.url.path.endswith("/chat/completions"),
            tokens_per_sec=0.0,
            error=str(exc),
        )
        with METRICS_LOCK:
            METRICS.total_errors += 1
            METRICS.active_requests = max(0, METRICS.active_requests - 1)
            METRICS.recent.append(record)
        _log_record(record)
        await client.aclose()
        raise

    response_headers = {
        k: v
        for k, v in upstream.headers.items()
        if k.lower() not in {"content-length", "transfer-encoding", "connection"}
    }

    is_streaming = False
    if request.url.path.endswith("/chat/completions") and isinstance(payload, dict):
        is_streaming = bool(payload.get("stream"))
    elif request.headers.get("accept", "").startswith("text/event-stream"):
        is_streaming = True
    elif upstream.headers.get("content-type", "").startswith("text/event-stream"):
        is_streaming = True

    if is_streaming:

        async def _iter() -> AsyncIterator[bytes]:
            first_chunk = True
            async for chunk in upstream.aiter_bytes():
                if first_chunk:
                    first_chunk = False
                yield chunk

        async def _close_upstream() -> None:
            total_ms = (time.perf_counter() - started) * 1000
            record = RequestRecord(
                request_id=request_id,
                total_ms=total_ms,
                ttft_ms=total_ms,
                queue_ms=None,
                stream=True,
                tokens_per_sec=0.0,
            )
            with METRICS_LOCK:
                METRICS.recent.append(record)
                METRICS.active_requests = max(0, METRICS.active_requests - 1)
            _log_record(record)
            await upstream.aclose()
            await client.aclose()

        return StreamingResponse(
            _iter(),
            status_code=upstream.status_code,
            headers=response_headers,
            media_type=upstream.headers.get("content-type"),
            background=BackgroundTask(_close_upstream),
        )

    content = await upstream.aread()
    await upstream.aclose()
    await client.aclose()

    total_ms = (time.perf_counter() - started) * 1000
    queue_ms, ttft_ms, batch_size = _parse_body_metrics(content, upstream.headers.get("content-type", ""))
    tokens_per_sec = 0.0
    record = RequestRecord(
        request_id=request_id,
        total_ms=total_ms,
        ttft_ms=ttft_ms,
        queue_ms=queue_ms,
        stream=False,
        tokens_per_sec=tokens_per_sec,
        batch_size=batch_size,
    )
    with METRICS_LOCK:
        METRICS.recent.append(record)
        METRICS.active_requests = max(0, METRICS.active_requests - 1)
    _log_record(record)

    return Response(
        content=content,
        status_code=upstream.status_code,
        headers=response_headers,
        media_type=upstream.headers.get("content-type"),
    )


fastapi_app = FastAPI(title="relay-serve proxy")


@fastapi_app.on_event("startup")
async def _startup() -> None:
    threading.Thread(target=_launch_relayserve, daemon=True).start()


@fastapi_app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok" if await _upstream_ready() else "loading"}


@fastapi_app.get("/metrics")
async def metrics() -> JSONResponse:
    with METRICS_LOCK:
        body = METRICS.snapshot()
    backend_metrics = await _fetch_backend_metrics()
    body["server"] = "relay-serve"
    body["engine"] = "relayserve"
    body["gateway"] = "relayserve"
    body["model"] = "relay-gguf"
    body["backend"] = backend_metrics
    if backend_metrics.get("available"):
        metrics_payload = backend_metrics.get("metrics")
        if isinstance(metrics_payload, dict):
            gpu = metrics_payload.get("gpu")
            if gpu is not None:
                body["gpu"] = gpu
            for key in ("active_requests", "queue_depth", "avg_ttft_ms", "p95_ttft_ms", "avg_total_ms", "p95_total_ms", "avg_tokens_per_sec"):
                if key in metrics_payload and body.get(key) is None:
                    body[key] = metrics_payload.get(key)
    return JSONResponse(body)


@fastapi_app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def catch_all(request: Request, path: str):
    return await _proxy(request)


@app.function(
    image=image,
    timeout=60 * 60,
    scaledown_window=10 * 60,
    max_containers=1,
)
@modal.asgi_app()
def serve():
    return fastapi_app
