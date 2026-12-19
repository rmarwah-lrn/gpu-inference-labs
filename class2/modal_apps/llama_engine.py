from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Deque, Optional

import httpx
import modal
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

APP_NAME = "llama-engine"
GGUF_URL = (
    "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/"
    "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
)
LLAMA_CPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"
LLAMA_PORT = 8080
LLAMA_ROOT = f"http://127.0.0.1:{LLAMA_PORT}"

app = modal.App(APP_NAME)

gguf_cache = modal.Volume.from_name("class2-gguf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry(LLAMA_CPP_IMAGE, add_python="3.11")
    .entrypoint([])
    .pip_install("fastapi>=0.110,<1", "httpx>=0.27,<1")
    .env(
        {
            "GGUF_URL": GGUF_URL,
            "GGUF_PATH": "/cache/models/model.gguf",
        }
    )
)

LLAMA_PROC: Optional[subprocess.Popen[bytes]] = None
LLAMA_LOCK = threading.Lock()


@dataclass
class RequestRecord:
    request_id: str
    total_ms: float
    ttft_ms: Optional[float]
    prompt_ms: Optional[float]
    predicted_ms: Optional[float]
    prompt_tokens: Optional[int]
    predicted_tokens: Optional[int]
    prompt_per_second: Optional[float]
    predicted_per_second: Optional[float]
    stream: bool
    tokens_per_sec: float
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
        prompt_ms = [r.prompt_ms for r in ok if r.prompt_ms is not None]
        predicted_ms = [r.predicted_ms for r in ok if r.predicted_ms is not None]
        totals = [r.total_ms for r in ok]
        tps = [r.tokens_per_sec for r in ok if r.tokens_per_sec > 0]
        prompt_tps = [r.prompt_per_second for r in ok if r.prompt_per_second is not None]
        predicted_tps = [r.predicted_per_second for r in ok if r.predicted_per_second is not None]
        prompt_tokens = [float(r.prompt_tokens) for r in ok if r.prompt_tokens is not None]
        predicted_tokens = [float(r.predicted_tokens) for r in ok if r.predicted_tokens is not None]
        return {
            "active_requests": self.active_requests,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "recent_count": len(records),
            "avg_ttft_ms": _mean(ttfts),
            "p95_ttft_ms": _percentile(ttfts, 95),
            "avg_prompt_ms": _mean(prompt_ms),
            "p95_prompt_ms": _percentile(prompt_ms, 95),
            "avg_predicted_ms": _mean(predicted_ms),
            "p95_predicted_ms": _percentile(predicted_ms, 95),
            "avg_total_ms": _mean(totals),
            "p95_total_ms": _percentile(totals, 95),
            "avg_tokens_per_sec": _mean(tps),
            "avg_prompt_per_second": _mean(prompt_tps),
            "avg_predicted_per_second": _mean(predicted_tps),
            "avg_prompt_tokens": _mean(prompt_tokens),
            "avg_predicted_tokens": _mean(predicted_tokens),
            "gpu": _gpu_snapshot(),
        }


METRICS = ServerMetrics()
METRICS_LOCK = threading.Lock()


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


def _gpu_snapshot() -> dict[str, Any]:
    try:
        if shutil.which("nvidia-smi") is not None:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
            devices: list[dict[str, Any]] = []
            for line in result.stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) < 3:
                    continue
                name, used_mb, total_mb = parts[0], parts[1], parts[2]
                try:
                    used = float(used_mb)
                except ValueError:
                    used = None
                try:
                    total = float(total_mb)
                except ValueError:
                    total = None
                devices.append(
                    {
                        "name": name,
                        "used_mb": used,
                        "total_mb": total,
                    }
                )
            if devices:
                used_vals = [d["used_mb"] for d in devices if isinstance(d.get("used_mb"), (int, float))]
                total_vals = [d["total_mb"] for d in devices if isinstance(d.get("total_mb"), (int, float))]
                return {
                    "available": True,
                    "source": "nvidia-smi",
                    "devices": devices,
                    "used_mb": max(used_vals) if used_vals else None,
                    "total_mb": max(total_vals) if total_vals else None,
                }
            return {"available": False, "source": "nvidia-smi", "reason": "no gpu rows returned"}

        import torch

        if not torch.cuda.is_available():
            return {"available": False, "source": "torch", "reason": "cuda unavailable"}
        return {
            "available": True,
            "source": "torch",
            "allocated_mb": torch.cuda.memory_allocated() / (1024**2),
            "reserved_mb": torch.cuda.memory_reserved() / (1024**2),
            "max_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
        }
    except Exception:
        return {"available": False, "source": "nvidia-smi", "reason": "snapshot failed"}


def _ensure_gguf() -> Path:
    gguf_path = Path(os.environ.get("GGUF_PATH", "/cache/models/model.gguf"))
    if gguf_path.exists():
        return gguf_path

    gguf_path.parent.mkdir(parents=True, exist_ok=True)
    url = os.environ.get("GGUF_URL", GGUF_URL)
    print(f"Downloading GGUF to {gguf_path} ...", flush=True)
    urllib.request.urlretrieve(url, str(gguf_path))
    print(f"GGUF ready ({gguf_path.stat().st_size // (1024 * 1024)} MB)", flush=True)
    return gguf_path


def _llama_binary() -> str:
    binary = shutil.which("llama-server")
    if binary:
        return binary

    fallback = "/app/llama-server"
    if Path(fallback).is_file():
        return fallback

    raise RuntimeError("llama-server not found in PATH inside llama.cpp image")


def _launch_llama_server() -> None:
    global LLAMA_PROC
    with LLAMA_LOCK:
        if LLAMA_PROC and LLAMA_PROC.poll() is None:
            return

        gguf_path = _ensure_gguf()
        llama_server = _llama_binary()
        print(f"Starting {llama_server} on :{LLAMA_PORT}", flush=True)
        LLAMA_PROC = subprocess.Popen(
            [
                llama_server,
                "--host",
                "0.0.0.0",
                "--port",
                str(LLAMA_PORT),
                "-m",
                str(gguf_path),
                "-c",
                "4096",
                "-ngl",
                "999",
            ],
            stdout=None,
            stderr=None,
        )


async def _upstream_ready() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{LLAMA_ROOT}/health")
            return resp.status_code < 500
    except Exception:
        return False


async def _wait_for_upstream(timeout_s: float = 600.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if await _upstream_ready():
            return
        await asyncio.sleep(1)
    raise RuntimeError("llama-server did not become ready before timeout")


def _log_record(record: RequestRecord) -> None:
    ttft = "n/a" if record.ttft_ms is None else f"{record.ttft_ms:.1f}"
    prompt = "n/a" if record.prompt_ms is None else f"{record.prompt_ms:.1f}"
    predicted = "n/a" if record.predicted_ms is None else f"{record.predicted_ms:.1f}"
    err = f" error={record.error}" if record.error else ""
    print(
        f"[llama-engine] {record.request_id} stream={record.stream} "
        f"ttft_ms={ttft} prompt_ms={prompt} predicted_ms={predicted} total_ms={record.total_ms:.1f} "
        f"tok/s={record.tokens_per_sec:.1f}{err}",
        flush=True,
    )


async def _proxy(request: Request):
    if LLAMA_PROC is None or LLAMA_PROC.poll() is not None:
        _launch_llama_server()
    await _wait_for_upstream()

    request_id = request.headers.get("X-Request-ID") or f"chatcmpl-{uuid.uuid4().hex[:12]}"
    body = await request.body()
    target_url = f"{LLAMA_ROOT}{request.url.path}"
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
            prompt_ms=None,
            predicted_ms=None,
            prompt_tokens=None,
            predicted_tokens=None,
            prompt_per_second=None,
            predicted_per_second=None,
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
            async for chunk in upstream.aiter_bytes():
                yield chunk

        async def _close_upstream() -> None:
            total_ms = (time.perf_counter() - started) * 1000
            record = RequestRecord(
                request_id=request_id,
                total_ms=total_ms,
                ttft_ms=total_ms,
                prompt_ms=None,
                predicted_ms=None,
                prompt_tokens=None,
                predicted_tokens=None,
                prompt_per_second=None,
                predicted_per_second=None,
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
    ttft_ms: Optional[float] = total_ms
    prompt_ms: Optional[float] = None
    predicted_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    predicted_tokens: Optional[int] = None
    prompt_per_second: Optional[float] = None
    predicted_per_second: Optional[float] = None
    tokens_per_sec = 0.0
    if upstream.headers.get("content-type", "").startswith("application/json"):
        try:
            parsed = json.loads(content)
            timings = parsed.get("timings") if isinstance(parsed, dict) else None
            if isinstance(timings, dict):
                if timings.get("prompt_ms") is not None:
                    prompt_ms = float(timings.get("prompt_ms"))
                    ttft_ms = prompt_ms
                if timings.get("predicted_ms") is not None:
                    predicted_ms = float(timings.get("predicted_ms"))
                if timings.get("prompt_n") is not None:
                    prompt_tokens = int(timings.get("prompt_n"))
                if timings.get("predicted_n") is not None:
                    predicted_tokens = int(timings.get("predicted_n"))
                if timings.get("prompt_per_second") is not None:
                    prompt_per_second = float(timings.get("prompt_per_second"))
                if timings.get("predicted_per_second") is not None:
                    predicted_per_second = float(timings.get("predicted_per_second"))
                if prompt_ms is not None or predicted_ms is not None:
                    total_ms = (prompt_ms or 0.0) + (predicted_ms or 0.0)
                if predicted_per_second is not None:
                    tokens_per_sec = predicted_per_second
                elif predicted_ms is not None and predicted_tokens is not None and predicted_ms > 0:
                    tokens_per_sec = predicted_tokens / max(predicted_ms / 1000.0, 1e-6)
        except Exception:
            pass

    record = RequestRecord(
        request_id=request_id,
        total_ms=total_ms,
        ttft_ms=ttft_ms,
        prompt_ms=prompt_ms,
        predicted_ms=predicted_ms,
        prompt_tokens=prompt_tokens,
        predicted_tokens=predicted_tokens,
        prompt_per_second=prompt_per_second,
        predicted_per_second=predicted_per_second,
        stream=False,
        tokens_per_sec=tokens_per_sec,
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


fastapi_app = FastAPI(title="llama-engine proxy")


@fastapi_app.on_event("startup")
async def _startup() -> None:
    threading.Thread(target=_launch_llama_server, daemon=True).start()


@fastapi_app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok" if await _upstream_ready() else "loading",
        "engine": "llama.cpp",
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    }


@fastapi_app.get("/metrics")
async def metrics() -> JSONResponse:
    with METRICS_LOCK:
        body = METRICS.snapshot()
    body["server"] = "llama-engine"
    body["model"] = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    body["engine"] = "llama.cpp"
    return JSONResponse(body)


@fastapi_app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def catch_all(request: Request, path: str):
    return await _proxy(request)


@app.function(
    image=image,
    gpu="T4",
    timeout=60 * 60,
    scaledown_window=10 * 60,
    max_containers=1,
    volumes={"/cache/models": gguf_cache},
)
@modal.asgi_app()
def serve():
    return fastapi_app
