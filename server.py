"""Shruti's custom frontend and FastAPI/Gradio ZeroGPU API."""
# ruff: noqa: I001, E402

# Required before torch, transformers, or inference for ZeroGPU CUDA emulation.
try:
    import spaces
except ImportError:
    class _MockSpaces:
        @staticmethod
        def GPU(func=None, **kwargs):
            if func is not None:
                return func
            def decorator(f):
                return f
            return decorator
    spaces = _MockSpaces()

# Backward compatibility shim for Gradio 4 with huggingface_hub >= 0.28
try:
    import huggingface_hub
    if not hasattr(huggingface_hub, "HfFolder"):
        huggingface_hub.HfFolder = type(
            "HfFolder", (), {
                "get_token": staticmethod(huggingface_hub.get_token),
                "save_token": staticmethod(lambda t: None),
                "delete_token": staticmethod(lambda: None),
            }
        )
except (ImportError, OSError):
    pass

import asyncio
import hashlib
import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
import uuid
from uuid import UUID

import anyio
import gradio as gr
import gradio.utils as _gr_utils

# Harmonize Gradio's lock/event acquisition outside active event loops
_orig_safe_get_lock = _gr_utils.safe_get_lock
_orig_safe_get_stop_event = _gr_utils.safe_get_stop_event


def _harmonized_safe_get_lock() -> asyncio.Lock:
    try:
        return asyncio.Lock()
    except Exception:
        return _orig_safe_get_lock()


def _harmonized_safe_get_stop_event() -> asyncio.Event:
    try:
        return asyncio.Event()
    except Exception:
        return _orig_safe_get_stop_event()


_gr_utils.safe_get_lock = _harmonized_safe_get_lock
_gr_utils.safe_get_stop_event = _harmonized_safe_get_stop_event
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi import HTTPException, Request
from pydantic import BaseModel

from chat_core import (
    MAX_CONTEXT,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    _canonicalize_explicit_scene,
    classify_image_intent,
)
from image_backend import (
    CanonicalPhotoRequest,
    GenerationCancelled,
    ImageJobState,
    PRIVATE_GENERATED_DIR,
    StructuredScene,
    load_image_runtime,
    parse_structured_scene,
    verify_image_output,
)
from image_service import ImageService
from inference import load_runtime
from visitors import VisitorStore

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("server")
runtime = None
image_runtime = None


def configure_logging():
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("inference").setLevel(logging.INFO)
    logging.getLogger("image_backend").setLevel(logging.INFO)
    # ZeroGPU scheduling URLs include short-lived credentials in query parameters.
    for name in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)


_REFUSAL_TRIGGERS = (
    "cannot generate", "can't generate", "wish i could generate",
    "cannot create visual", "can't create visual", "unable to generate",
    "don't have a picture", "dont have a picture", "don't have a photo",
    "turn around and smile at me", "turn around and smile",
    "i'll snap one right now", "snap one right now",
)
_ACK_SCENE_PREFIXES = (
    "in ", "at ", "on ", "by ", "near ", "inside ", "outside ",
    "under ", "among ", "beside ", "around ", "through ", "across ",
    "between ", "over ", "behind ", "wearing ", "holding ", "with ",
    "standing ", "sitting ", "lying ", "kneeling ", "reclining ",
    "posing ", "drinking ", "eating ", "doing ", "walking ", "looking ", "smiling ",
)


def _format_photo_ack(
    intent_res: Any,
    *,
    scene_emoji: str = "📸✨",
    selfie_ack: str = "I'd love to! Taking a sweet selfie for you right now... 📸✨",
    generic_ack: str = "I'd love to! Taking that photo for you right now... 📸✨",
) -> str:
    """Format a grammatical /chat acknowledgement string for an explicit photo intent."""
    raw_scene = (getattr(intent_res, "scene", "") or "").strip()
    clean_ack_scene = raw_scene.lower().removeprefix("in ").removeprefix("to ").strip()
    if (
        raw_scene
        and raw_scene not in ("candid smartphone selfie", "candid portrait", "sweet candid selfie")
        and clean_ack_scene not in ("nude", "naked", "topless", "undress", "undressed", "nudes", "right now", "right now?")
        and len(raw_scene) <= 55
        and not raw_scene.lower().startswith(("to ", "close-up", "full-body"))
    ):
        canonical_loc = _canonicalize_explicit_scene(raw_scene)
        if canonical_loc != raw_scene:
            scene_desc = canonical_loc
        elif raw_scene.lower().startswith(_ACK_SCENE_PREFIXES):
            scene_desc = raw_scene
        else:
            scene_desc = f"in {raw_scene}"
        return f"I'd love to! Taking that photo {scene_desc} for you right now... {scene_emoji}"
    if getattr(intent_res, "is_selfie", False):
        return selfie_ack
    return generic_ack


@spaces.GPU(size="large", duration=60)
def generate_on_gpu(message: str, user_name: str, history: list[dict[str, str]]):
    if runtime is None:
        raise RuntimeError("The model is not loaded.")
    yield from runtime.stream(message, user_name, history)


def _cancel_flag_path(session_id: str, request_id: str) -> Path | None:
    """Return deterministic hashed cancel flag path under PRIVATE_GENERATED_DIR, or None if request_id is empty."""
    clean_req = (request_id or "").strip()
    if not clean_req:
        return None
    clean_sess = (session_id or "").strip() or "default"
    digest = hashlib.sha256(f"{clean_sess}\0{clean_req}".encode("utf-8")).hexdigest()
    return PRIVATE_GENERATED_DIR / f".cancel_{digest}"


def _touch_cancel_flag(cancel_path: Path | None) -> None:
    if cancel_path is None:
        return
    try:
        cancel_path.parent.mkdir(parents=True, exist_ok=True)
        cancel_path.touch(exist_ok=True)
    except OSError:
        LOGGER.debug("Could not write cancel flag %s", cancel_path, exc_info=True)


def _clear_cancel_flag(cancel_path: Path | None) -> None:
    if cancel_path is None:
        return
    try:
        cancel_path.unlink(missing_ok=True)
    except OSError:
        LOGGER.debug("Could not unlink cancel flag %s", cancel_path, exc_info=True)


class _FileCancelToken:
    """Local cancel token checking an optional threading.Event and/or hashed filesystem flag."""

    def __init__(self, event: threading.Event | None = None, cancel_path: Path | None = None):
        self._event = event
        self._cancel_path = cancel_path

    def is_set(self) -> bool:
        if self._event is not None and self._event.is_set():
            return True
        if self._cancel_path is not None and self._cancel_path.is_file():
            return True
        return False


@spaces.GPU(size="large", duration=120)
def generate_image_on_gpu(
    scene: str,
    user_name: str,
    request_id: str = "",
    is_selfie: bool | None = None,
    session_id: str = "",
    **kwargs: Any,
):
    global image_runtime
    if image_runtime is None:
        provider = os.environ.get("IMAGE_PROVIDER", "moss").strip().lower()
        try:
            image_runtime = load_image_runtime(provider_name=provider)
        except Exception as err:
            LOGGER.error("Lazy loading of image runtime failed (%s): %s", provider, err)
            raise RuntimeError(f"The image model could not be loaded: {err}") from err
    if image_runtime is None:
        raise RuntimeError("The image model is not loaded.")
    cancel_token = kwargs.pop("cancel_token", None) or _FileCancelToken(
        cancel_path=_cancel_flag_path(session_id, request_id)
    )
    return image_runtime.generate(
        scene=scene,
        user_name=user_name,
        request_id=request_id,
        is_selfie=is_selfie,
        session_id=session_id,
        cancel_token=cancel_token,
        **kwargs,
    )


def _next_item(iterator):
    try:
        return False, next(iterator)
    except StopIteration:
        return True, None


async def _join_thread_task(task):
    """Wait through raw asyncio cancellation as well as AnyIO cancel scopes."""
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise RuntimeError("The inference cleanup worker was unexpectedly cancelled.")


class VisitRequest(BaseModel):
    visit_id: UUID


class ImageRequest(BaseModel):
    scene: str = ""
    user_name: str = ""
    request_id: str = ""
    session_id: str = ""
    is_selfie: bool | None = None
    original_user_instruction: str = ""
    structured_scene: dict[str, Any] | None = None
    created_at: float | None = None
    epoch: int = 0
    wait: bool | None = None
    sync: bool | None = None


_MAX_SCHEDULER_JOBS = 512
_MAX_RATE_LIMIT_KEYS = 4096
_DEFAULT_RATE_LIMIT_SESSION = 5
_DEFAULT_RATE_LIMIT_IP = 12
_DEFAULT_RATE_LIMIT_WINDOW = 60.0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def _get_header(request: Any, name: str) -> str:
    """Case-insensitively extract a header value from FastAPI Request, gr.Request, or dict-like headers."""
    if request is None:
        return ""
    headers = getattr(request, "headers", None)
    if headers is None:
        return ""
    target = name.lower()
    if isinstance(headers, Mapping):
        pairs = headers.items()
    elif (
        type(headers).__name__ == "Obj"
        and getattr(type(headers), "__module__", "").startswith("gradio.")
        and hasattr(headers, "__dict__")
    ):
        pairs = vars(headers).items()
    else:
        items_fn = getattr(headers, "items", None)
        if callable(items_fn):
            pairs = items_fn()
        else:
            get_fn = getattr(headers, "get", None)
            if callable(get_fn):
                val = get_fn(name) or get_fn(target)
                if val is not None:
                    return str(val)
                return ""
            if hasattr(headers, "__dict__"):
                pairs = vars(headers).items()
            else:
                return ""
    values = [str(v) for k, v in pairs if str(k).lower() == target and v is not None]
    if values:
        return ", ".join(values)
    return ""


def _extract_client_ip(request: Any) -> str:
    """Extract client IP using rightmost non-empty X-Forwarded-For hop, else request.client.host, else 'unknown'."""
    if request is None:
        return "unknown"
    xff = _get_header(request, "x-forwarded-for")
    if xff:
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        if hops:
            return hops[-1]
    client = getattr(request, "client", None)
    if client is not None:
        host = getattr(client, "host", None)
        if host is None and isinstance(client, dict):
            host = client.get("host")
        if host:
            clean_host = str(host).strip()
            if clean_host:
                return clean_host
    return "unknown"


def _parse_origin_tuple(raw_url: str) -> tuple[str, str, int] | None:
    """Parse an HTTP(S) URL into normalized (scheme, hostname, effective_port)."""
    try:
        parsed = urlsplit(raw_url.strip())
        port = parsed.port
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        return None
    eff_port = port if port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, eff_port)


def _expected_request_origins(request: Any) -> set[tuple[str, str, int]]:
    """Build allowed (scheme, hostname, port) origins from the incoming request and SPACE_HOST."""
    origins: set[tuple[str, str, int]] = set()
    url_str = str(getattr(request, "url", "") or "").strip()
    url_parsed = None
    if url_str:
        try:
            url_parsed = urlsplit(url_str)
        except ValueError:
            url_parsed = None

    xfp = _get_header(request, "x-forwarded-proto").split(",")[0].strip().lower()
    req_scheme = xfp if xfp in ("http", "https") else (
        (url_parsed.scheme.lower() if url_parsed and url_parsed.scheme else "") or "http"
    )

    host_candidates: list[str] = []
    host_hdr = _get_header(request, "host").strip()
    if host_hdr:
        host_candidates.append(host_hdr)
    if url_parsed and url_parsed.netloc:
        host_candidates.append(url_parsed.netloc)
    if not host_candidates or any(h.split(":")[0].lower() in ("localhost", "127.0.0.1", "0.0.0.0") for h in host_candidates):
        xfh = _get_header(request, "x-forwarded-host").split(",")[0].strip()
        if xfh:
            host_candidates.append(xfh)

    for raw_host in host_candidates:
        try:
            hp = urlsplit(f"//{raw_host}")
            port = hp.port
        except ValueError:
            continue
        hostname = (hp.hostname or "").lower()
        if not hostname:
            continue
        eff_port = port if port is not None else (443 if req_scheme == "https" else 80)
        origins.add((req_scheme, hostname, eff_port))

    space_host = os.environ.get("SPACE_HOST", "").strip().lower()
    if space_host:
        parsed_space = _parse_origin_tuple(f"https://{space_host}")
        if parsed_space is not None:
            origins.add(parsed_space)

    return origins


def _validate_request_origin(request: Any) -> None:
    """Reject cross-site Origin or Referer headers with 403 while permitting missing-Origin REST calls."""
    if request is None:
        return
    origin = _get_header(request, "origin").strip()
    referer = _get_header(request, "referer").strip()
    sec_fetch_site = _get_header(request, "sec-fetch-site").strip().lower()

    if sec_fetch_site == "cross-site":
        raise HTTPException(403, "Cross-site request rejected.")

    if origin:
        if origin.lower() == "null":
            if sec_fetch_site in ("same-origin", "same-site"):
                return
            raise HTTPException(403, "Untrusted null origin rejected.")
        parsed_origin = _parse_origin_tuple(origin)
        if parsed_origin is None or parsed_origin not in _expected_request_origins(request):
            raise HTTPException(403, "Cross-site origin rejected.")
        return

    if referer:
        parsed_referer = _parse_origin_tuple(referer)
        if parsed_referer is None or parsed_referer not in _expected_request_origins(request):
            raise HTTPException(403, "Cross-site referer rejected.")


def _prune_rate_map(buckets: dict[Any, list[float]], now: float, window: float) -> None:
    """Evict expired timestamps and remove empty keys across the rate-limit bucket map."""
    stale_keys: list[Any] = []
    for key, timestamps in buckets.items():
        fresh = [t for t in timestamps if now - t < window]
        if fresh:
            buckets[key] = fresh
        else:
            stale_keys.append(key)
    for key in stale_keys:
        buckets.pop(key, None)


def _record_rate_entry(buckets: dict[Any, list[float]], key: Any, timestamps: list[float], max_keys: int) -> None:
    """Record a rate-limit key at recency tail while keeping total keys bounded <= max_keys."""
    buckets.pop(key, None)
    while len(buckets) >= max_keys:
        buckets.pop(next(iter(buckets)))
    buckets[key] = timestamps


class SharedGPUScheduler:
    """Coordinates text LLM and diffusion image generation under ZeroGPU to prevent overlapping GPU usage."""

    def __init__(self, image_backend=None, gpu_lock: asyncio.Lock | None = None):
        self._gpu_lock = gpu_lock if gpu_lock is not None else asyncio.Lock()
        self.image_backend = image_backend
        self._jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = asyncio.Lock()
        self._cancel_path_refs: dict[Path, int] = {}
        self._cancel_ref_lock = threading.Lock()

    async def register_job(self, request: CanonicalPhotoRequest) -> dict[str, Any]:
        """Register a new photo job in QUEUED state with an associated cancellation event and token."""
        job_id = request.request_id
        cancel_path = _cancel_flag_path(request.session_id, request.request_id)
        record = {
            "job_id": job_id,
            "request_id": request.request_id,
            "session_id": request.session_id,
            "state": ImageJobState.QUEUED,
            "status": ImageJobState.QUEUED.value,
            "request": request,
            "created_at": request.created_at,
            "started_at": None,
            "completed_at": None,
            "cancel_event": threading.Event(),
            "cancel_path": cancel_path,
            "cancel_token": secrets.token_urlsafe(24),
            "result": None,
            "error": None,
            "task": None,
        }
        terminal_values = {
            ImageJobState.COMPLETED.value,
            ImageJobState.FAILED.value,
            ImageJobState.CANCELLED.value,
        }
        async with self._jobs_lock:
            self._jobs.pop(job_id, None)
            self._jobs[job_id] = record
            if len(self._jobs) > _MAX_SCHEDULER_JOBS:
                terminal_keys = [
                    k
                    for k, v in self._jobs.items()
                    if k != job_id
                    and (getattr(v.get("state"), "value", v.get("state")) in terminal_values)
                ]
                for k in terminal_keys:
                    self._jobs.pop(k, None)
                while len(self._jobs) > _MAX_SCHEDULER_JOBS:
                    evict_key = next((k for k in self._jobs if k != job_id), None)
                    if evict_key is None:
                        break
                    self._jobs.pop(evict_key, None)
        if cancel_path is not None:
            with self._cancel_ref_lock:
                self._cancel_path_refs[cancel_path] = self._cancel_path_refs.get(cancel_path, 0) + 1
        return record

    async def get_job_status(self, job_id_or_request_id: str) -> dict[str, Any] | None:
        """Lookup current lifecycle state and metadata for a job."""
        clean_id = job_id_or_request_id.strip()
        async with self._jobs_lock:
            record = self._jobs.get(clean_id)
            if not record:
                for r in self._jobs.values():
                    if r.get("request_id") == clean_id:
                        record = r
                        break
            if record:
                res = {
                    "status": record["state"].value if hasattr(record["state"], "value") else str(record["state"]),
                    "state": record["state"].value if hasattr(record["state"], "value") else str(record["state"]),
                    "job_id": record["job_id"],
                    "request_id": record["request_id"],
                    "session_id": record["session_id"],
                    "created_at": record["created_at"],
                    "started_at": record.get("started_at"),
                    "completed_at": record.get("completed_at"),
                    "error": record.get("error"),
                }
                if record.get("result"):
                    res.update(record["result"])
                res.pop("cancel_token", None)
                return res
        return None

    async def cancel_job(self, job_id_or_request_id: str, cancel_token: str | None = None) -> dict[str, Any]:
        """Signal cancellation for a queued or running job, verifying cancel_token if provided."""
        clean_id = job_id_or_request_id.strip()
        async with self._jobs_lock:
            record = self._jobs.get(clean_id)
            if not record:
                for r in self._jobs.values():
                    if r.get("request_id") == clean_id:
                        record = r
                        break
            if record:
                if cancel_token is not None:
                    expected_token = record.get("cancel_token") or ""
                    if (
                        not expected_token
                        or not isinstance(cancel_token, str)
                        or not secrets.compare_digest(expected_token, cancel_token)
                    ):
                        return {
                            "status": "UNAUTHORIZED",
                            "job_id": record["job_id"],
                            "request_id": record["request_id"],
                        }
                current_state = record["state"]
                if current_state in (ImageJobState.QUEUED, ImageJobState.RUNNING):
                    record["cancel_event"].set()
                    _touch_cancel_flag(record.get("cancel_path"))
                    record["state"] = ImageJobState.CANCELLED
                    record["status"] = ImageJobState.CANCELLED.value
                    record["completed_at"] = record.get("completed_at") or time.time()
                    task = record.get("task")
                    if task and not task.done():
                        task.cancel()
                    return {
                        "status": ImageJobState.CANCELLED.value,
                        "state": ImageJobState.CANCELLED.value,
                        "job_id": record["job_id"],
                        "request_id": record["request_id"],
                    }
                state_val = current_state.value if hasattr(current_state, "value") else str(current_state)
                return {
                    "status": state_val,
                    "state": state_val,
                    "job_id": record["job_id"],
                    "request_id": record["request_id"],
                }
        return {"status": "NOT_FOUND", "job_id": clean_id}

    async def schedule_text_generation(self, runner, message: str, user_name: str, history: list[dict[str, str]]):
        """Serialize text LLM streaming under GPU lock."""
        async with self._gpu_lock:
            iterator = runner(message, user_name, history)
            pending = None
            try:
                while True:
                    pending = asyncio.create_task(asyncio.to_thread(_next_item, iterator))
                    done, value = await asyncio.shield(pending)
                    pending = None
                    if done:
                        break
                    yield value
            finally:
                with anyio.CancelScope(shield=True):
                    if pending is not None:
                        try:
                            await _join_thread_task(pending)
                        except Exception:
                            logging.getLogger(__name__).debug("Worker ended during cleanup", exc_info=True)
                    closer = asyncio.create_task(asyncio.to_thread(iterator.close))
                    await _join_thread_task(closer)

    async def schedule_image_generation(
        self,
        request: CanonicalPhotoRequest,
        dispatch_fn,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Schedule and execute an image generation job under the GPU lock."""
        record = await self.register_job(request)
        cancel_event = record["cancel_event"]
        cancel_path = record.get("cancel_path")
        cleaned = False

        def _cleanup_cancel_flag() -> None:
            nonlocal cleaned
            if cleaned:
                return
            cleaned = True
            if cancel_path is None:
                return
            should_unlink = False
            with self._cancel_ref_lock:
                remaining = self._cancel_path_refs.get(cancel_path, 0) - 1
                if remaining <= 0:
                    self._cancel_path_refs.pop(cancel_path, None)
                    should_unlink = True
                else:
                    self._cancel_path_refs[cancel_path] = remaining
            if should_unlink:
                _clear_cancel_flag(cancel_path)

        def _mark_cancelled() -> dict[str, Any]:
            record["state"] = ImageJobState.CANCELLED
            record["status"] = ImageJobState.CANCELLED.value
            record["completed_at"] = record.get("completed_at") or time.time()
            return {
                "status": ImageJobState.CANCELLED.value,
                "state": ImageJobState.CANCELLED.value,
                "job_id": record["job_id"],
                "request_id": record["request_id"],
            }

        async def _execute_job():
            try:
                if cancel_event.is_set():
                    return _mark_cancelled()
                async with self._gpu_lock:
                    if cancel_event.is_set():
                        return _mark_cancelled()
                    _clear_cancel_flag(cancel_path)
                    record["state"] = ImageJobState.RUNNING
                    record["status"] = ImageJobState.RUNNING.value
                    record["started_at"] = time.time()
                    local_token = _FileCancelToken(event=cancel_event, cancel_path=cancel_path)
                    worker_task = asyncio.create_task(
                        asyncio.to_thread(
                            dispatch_fn,
                            scene=request.original_user_instruction,
                            user_name=request.user_name,
                            request_id=request.request_id,
                            is_selfie=request.is_selfie,
                            session_id=request.session_id,
                            cancel_token=local_token,
                        )
                    )
                    try:
                        res = await asyncio.shield(worker_task)
                        if cancel_event.is_set() or local_token.is_set():
                            raise GenerationCancelled("Diffusion generation cancelled")
                        # Output verification: verify existence, size > 1024, and magic header
                        img_id = res.get("image_id")
                        if img_id:
                            for ext in (".webp", ".png"):
                                target_file = PRIVATE_GENERATED_DIR / f"{img_id}{ext}"
                                if target_file.is_file():
                                    if not verify_image_output(target_file, min_size=1024):
                                        raise RuntimeError(f"Output verification failed for {target_file}")
                                    break

                        record["state"] = ImageJobState.COMPLETED
                        record["status"] = ImageJobState.COMPLETED.value
                        record["completed_at"] = time.time()
                        result_copy = dict(res)
                        result_copy["job_id"] = record["job_id"]
                        result_copy["status"] = ImageJobState.COMPLETED.value
                        result_copy.pop("cancel_token", None)
                        record["result"] = result_copy
                        return {**result_copy, "cancel_token": record["cancel_token"]}
                    except asyncio.CancelledError:
                        cancel_event.set()
                        _touch_cancel_flag(cancel_path)
                        _mark_cancelled()
                        with anyio.CancelScope(shield=True):
                            try:
                                await _join_thread_task(worker_task)
                            except Exception:
                                LOGGER.debug("Image worker ended during cancellation", exc_info=True)
                        raise
                    except Exception as exc:
                        if isinstance(exc, GenerationCancelled) or cancel_event.is_set() or local_token.is_set():
                            return _mark_cancelled()
                        record["state"] = ImageJobState.FAILED
                        record["status"] = ImageJobState.FAILED.value
                        record["error"] = str(exc)
                        raise
            except asyncio.CancelledError:
                cancel_event.set()
                _mark_cancelled()
                raise
            finally:
                _cleanup_cancel_flag()

        if wait:
            return await _execute_job()

        def _on_task_done(done_task: asyncio.Task) -> None:
            _cleanup_cancel_flag()
            if not done_task.cancelled():
                done_task.exception()

        task = asyncio.create_task(_execute_job())
        task.add_done_callback(_on_task_done)
        record["task"] = task
        return {
            "status": ImageJobState.QUEUED.value,
            "state": ImageJobState.QUEUED.value,
            "job_id": record["job_id"],
            "request_id": record["request_id"],
            "cancel_token": record["cancel_token"],
        }


class IntentRequest(BaseModel):
    message: str = ""
    history: list[dict[str, Any]] = []


def create_app(
    engine=None,
    runner=None,
    visitor_store=None,
    image_service=None,
    image_runner=None,
):
    app = gr.Server(title="Shruti", version="2.0.0")
    generate = runner or generate_on_gpu
    counter = visitor_store if visitor_store is not None else VisitorStore()
    image_backend = image_service if image_service is not None else ImageService()

    # Shared asynchronous GPU execution gate preventing any concurrent CUDA dispatch
    gpu_gate = asyncio.Lock()
    session_rate_limits: dict[tuple[str, str], list[float]] = {}
    ip_rate_limits: dict[str, list[float]] = {}
    rate_lock = asyncio.Lock()
    app.state.rate_limit_maps = (session_rate_limits, ip_rate_limits)
    app.state.view_auth_counts = {"bearer": 0, "query_deprecated": 0}
    view_auth_lock = threading.Lock()
    no_referrer_headers = {"Referrer-Policy": "no-referrer"}
    no_store_headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
    scheduler = SharedGPUScheduler(image_backend=image_backend, gpu_lock=gpu_gate)

    def _dispatch_image(
        scene: str = "",
        user_name: str = "",
        request_id: str = "",
        is_selfie: bool | None = None,
        session_id: str = "",
        cancel_token: Any = None,
        **kwargs: Any,
    ):
        if image_runner is not None:
            return image_runner(
                scene=scene,
                user_name=user_name,
                request_id=request_id,
                is_selfie=is_selfie,
                session_id=session_id,
                cancel_token=cancel_token,
                **kwargs,
            )
        is_prod = bool(
            os.environ.get("SPACE_ID")
            or os.environ.get("PRODUCTION", "").lower() == "true"
            or os.environ.get("SPACES_ZERO_GPU")
        )
        use_gpu_fn = is_prod or (image_runtime is not None and not getattr(image_runtime, "is_mock", False))
        if not use_gpu_fn and hasattr(image_backend, "generate"):
            return image_backend.generate(
                scene=scene,
                user_name=user_name,
                request_id=request_id,
                is_selfie=is_selfie,
                session_id=session_id,
                cancel_token=cancel_token,
                **kwargs,
            )
        safe_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("cancel_token", "cancellation_token", "cancel_event")
            and not isinstance(v, (threading.Event, asyncio.Event, asyncio.Lock, _FileCancelToken))
        }
        return generate_image_on_gpu(
            scene=scene,
            user_name=user_name,
            request_id=request_id,
            is_selfie=is_selfie,
            session_id=session_id,
            **safe_kwargs,
        )

    @app.post("/api/image/intent")
    def get_image_intent(body: IntentRequest):
        res = classify_image_intent(body.message, history=body.history)
        return JSONResponse({
            "intent": res.intent,
            "is_explicit": res.is_explicit,
            "scene": res.scene,
            "is_followup": res.is_followup,
            "is_selfie": res.is_selfie,
        }, headers=no_store_headers)

    @app.get("/api/image/status/{job_id}")
    async def get_image_status(job_id: str, session_id: str = "default"):
        status_info = await scheduler.get_job_status(job_id)
        if status_info is not None:
            return JSONResponse(status_info, headers=no_store_headers)
        if hasattr(image_backend, "get_request_status"):
            st = image_backend.get_request_status(job_id, session_id)
            return JSONResponse(st, headers=no_store_headers)
        return JSONResponse({"status": "NOT_FOUND"}, headers=no_store_headers)

    @app.post("/api/image/cancel/{job_id}")
    async def cancel_image(job_id: str, request: Request, cancel_token: str = ""):
        try:
            _validate_request_origin(request)
        except HTTPException as err:
            raise HTTPException(
                err.status_code,
                err.detail,
                headers={**(err.headers or {}), **no_referrer_headers},
            ) from None
        header_token = _get_header(request, "x-cancel-token").strip()
        query_token = (cancel_token or "").strip()
        body_token = ""
        if not header_token and not query_token:
            raw_body = await request.body()
            if raw_body:
                try:
                    payload = json.loads(raw_body)
                except (ValueError, TypeError):
                    payload = None
                if isinstance(payload, dict):
                    raw_tok = payload.get("cancel_token")
                    if isinstance(raw_tok, str):
                        body_token = raw_tok.strip()
        provided_token = header_token or query_token or body_token
        if not provided_token:
            raise HTTPException(403, "Missing or invalid cancel token.", headers=no_referrer_headers)
        cancel_info = await scheduler.cancel_job(job_id, cancel_token=provided_token)
        status_val = cancel_info.get("status")
        if status_val in ("UNAUTHORIZED", "NOT_FOUND"):
            raise HTTPException(403, "Missing or invalid cancel token.", headers=no_referrer_headers)
        if status_val in (ImageJobState.COMPLETED.value, ImageJobState.FAILED.value):
            return JSONResponse(cancel_info, status_code=409, headers=no_store_headers)
        if status_val != ImageJobState.CANCELLED.value:
            raise HTTPException(403, "Missing or invalid cancel token.", headers=no_referrer_headers)
        return JSONResponse(cancel_info, headers=no_store_headers)

    @app.get("/api/image/config")
    def image_config():
        return JSONResponse(image_backend.status, headers=no_store_headers)

    @app.get("/api/image/view/{image_id}")
    def view_authorized_image(image_id: str, request: Request, token: str = "", session: str = ""):
        """Authorized private image access: strictly enforces capability-token validation."""
        clean_id = Path(image_id).name
        auth_header = _get_header(request, "authorization").strip()
        auth_parts = auth_header.split(None, 1) if auth_header else []
        used_deprecated_query = False
        if auth_parts and auth_parts[0].lower() == "bearer":
            clean_token = auth_parts[1].strip() if len(auth_parts) > 1 else ""
        else:
            clean_token = token.strip() or session.strip()
            used_deprecated_query = bool(clean_token)

        if hasattr(image_backend, "get_authorized_image"):
            result = image_backend.get_authorized_image(clean_id, clean_token)
            # Support both (path, status) tuple and raw Path for backward compatibility
            if isinstance(result, tuple):
                path, status = result
            else:
                path, status = result, ("ok" if result is not None else "unauthorized")

            if status == "ok" and path is not None and path.is_file():
                resp_headers = {
                    "Cache-Control": "private, no-store",
                    **no_referrer_headers,
                }
                if used_deprecated_query:
                    resp_headers["Deprecation"] = "true"
                    LOGGER.info("Deprecated query token auth used on /api/image/view/%s", clean_id)
                with view_auth_lock:
                    auth_mode = "query_deprecated" if used_deprecated_query else "bearer"
                    app.state.view_auth_counts[auth_mode] += 1
                return FileResponse(
                    path,
                    media_type="image/webp" if path.suffix == ".webp" else "image/jpeg",
                    headers=resp_headers,
                )
            if status == "expired":
                raise HTTPException(
                    404,
                    "This generated image has expired or was removed by container cleanup.",
                    headers=no_referrer_headers,
                )
        raise HTTPException(
            403,
            "Access to this generated photo requires a valid capability token.",
            headers=no_referrer_headers,
        )

    @app.api(name="chat", concurrency_limit=1, concurrency_id="gpu_execution", stream_every=0.1)
    # Gradio uses the annotation as the wire output type even for generator endpoints.
    async def chat(message: str, user_name: str, history: list[dict[str, str]]) -> str:
        """Stream a reply; history contains previous complete user/assistant pairs."""
        intent_res = classify_image_intent(message, history=history)
        is_explicit = intent_res.is_explicit
        overridden = False

        if is_explicit:
            yield _format_photo_ack(intent_res)
            return

        yielded_any = False
        async with gpu_gate:
            try:
                iterator = generate(message, user_name, history)
            except Exception:
                if is_explicit:
                    yield _format_photo_ack(
                        intent_res,
                        scene_emoji="📸💕",
                        selfie_ack="I'd love to! Taking a sweet selfie for you right now... ✨",
                        generic_ack="I'd love to! Snapping a photo for you right now... 📸💕",
                    )
                    return
                raise
            pending = None
            try:
                while True:
                    pending = asyncio.create_task(asyncio.to_thread(_next_item, iterator))
                    done, value = await asyncio.shield(pending)
                    pending = None
                    if done:
                        break
                    yielded_any = True
                    if is_explicit:
                        val_lower = value.lower()
                        if overridden or any(t in val_lower for t in _REFUSAL_TRIGGERS):
                            overridden = True
                            value = _format_photo_ack(
                                intent_res,
                                scene_emoji="📸💕",
                                selfie_ack="I'd love to! Taking a sweet selfie for you right now... ✨",
                                generic_ack="I'd love to! Snapping a photo for you right now... 📸💕",
                            )
                    yield value
            except (ValueError, TimeoutError) as error:
                raise gr.Error(str(error)) from error
            except Exception:
                if is_explicit and not yielded_any:
                    yield _format_photo_ack(
                        intent_res,
                        scene_emoji="📸💕",
                        selfie_ack="I'd love to! Taking a sweet selfie for you right now... ✨",
                        generic_ack="I'd love to! Snapping a photo for you right now... 📸💕",
                    )
                    return
                raise
            finally:
                # Shield cleanup from ASGI cancellation, including a browser Stop request.
                with anyio.CancelScope(shield=True):
                    if pending is not None:
                        try:
                            await _join_thread_task(pending)
                        except Exception:
                            logging.getLogger(__name__).debug("Worker ended during cleanup", exc_info=True)
                    closer = asyncio.create_task(asyncio.to_thread(iterator.close))
                    await _join_thread_task(closer)

    async def _enforce_rate_limits(client_ip: str, clean_session: str) -> None:
        now = time.time()
        window = _env_float("SHRUTI_RATE_LIMIT_WINDOW", _DEFAULT_RATE_LIMIT_WINDOW)
        session_limit = _env_int("SHRUTI_RATE_LIMIT_SESSION", _DEFAULT_RATE_LIMIT_SESSION)
        ip_limit = _env_int("SHRUTI_RATE_LIMIT_IP", _DEFAULT_RATE_LIMIT_IP)
        session_key = (client_ip, clean_session)
        async with rate_lock:
            _prune_rate_map(session_rate_limits, now, window)
            _prune_rate_map(ip_rate_limits, now, window)
            session_ts = session_rate_limits.get(session_key, [])
            ip_ts = ip_rate_limits.get(client_ip, [])
            if len(session_ts) >= session_limit or len(ip_ts) >= ip_limit:
                raise HTTPException(429, "Rate limit exceeded. Please wait a moment before requesting another photo.")
            session_ts.append(now)
            ip_ts.append(now)
            _record_rate_entry(session_rate_limits, session_key, session_ts, _MAX_RATE_LIMIT_KEYS)
            _record_rate_entry(ip_rate_limits, client_ip, ip_ts, _MAX_RATE_LIMIT_KEYS)

    async def _run_image_request(body: ImageRequest, request: Any = None) -> dict[str, Any]:
        """Shared rate-limited, scheduler-managed image generation helper for Gradio API and REST."""
        client_ip = _extract_client_ip(request)
        clean_session = body.session_id.strip() or "anonymous"
        await _enforce_rate_limits(client_ip, clean_session)

        orig_instr = body.original_user_instruction.strip() or body.scene.strip()
        is_selfie = body.is_selfie
        if body.structured_scene:
            if isinstance(body.structured_scene, dict):
                structured_scene = StructuredScene.from_dict(body.structured_scene)
            else:
                structured_scene = body.structured_scene
        else:
            structured_scene = parse_structured_scene(orig_instr, is_selfie=is_selfie)

        canon_req = CanonicalPhotoRequest(
            request_id=body.request_id.strip() or uuid.uuid4().hex,
            session_id=body.session_id.strip() or "default",
            user_name=body.user_name.strip() or "you",
            original_user_instruction=orig_instr,
            structured_scene=structured_scene,
            is_selfie=is_selfie,
            created_at=body.created_at or time.time(),
            epoch=body.epoch or 0,
        )
        should_wait = True if (body.wait is None and body.sync is None) else bool(body.wait or body.sync)
        return await scheduler.schedule_image_generation(
            request=canon_req,
            dispatch_fn=_dispatch_image,
            wait=should_wait,
        )

    @app.api(name="generate_image", concurrency_limit=1, concurrency_id="gpu_execution")
    async def api_generate_image(
        scene: str = "",
        user_name: str = "",
        request_id: str = "",
        is_selfie: bool | None = None,
        session_id: str = "",
        original_user_instruction: str = "",
        request: gr.Request = None,
    ) -> dict:
        """Gradio queue-managed on-demand image generation endpoint (carries HF ZeroGPU iframe auth)."""
        try:
            return await _run_image_request(
                ImageRequest(
                    scene=scene,
                    user_name=user_name,
                    request_id=request_id,
                    is_selfie=is_selfie,
                    session_id=session_id,
                    original_user_instruction=original_user_instruction,
                ),
                request=request,
            )
        except HTTPException as http_err:
            raise gr.Error(str(http_err.detail)) from http_err
        except Exception as err:
            LOGGER.exception("Gradio image generation failed: %s", err)
            raise gr.Error(f"Image generation failed: {err}") from err

    @app.post("/api/image")
    async def generate_image(body: ImageRequest, request: Request):
        try:
            _validate_request_origin(request)
            result = await _run_image_request(body, request=request)
            return JSONResponse(result, headers=no_store_headers)
        except HTTPException as err:
            raise HTTPException(
                err.status_code,
                err.detail,
                headers={**(err.headers or {}), **no_referrer_headers},
            ) from None
        except Exception as err:
            LOGGER.exception("Image generation failed: %s", err)
            raise HTTPException(
                503,
                f"Image generation is temporarily unavailable: {err}",
                headers=no_referrer_headers,
            ) from None

    @app.get("/api/visitors")
    def visitor_total():
        try:
            return JSONResponse({"visitors": counter.total()}, headers={"Cache-Control": "no-store"})
        except Exception:
            raise HTTPException(503, "Visitor count is temporarily unavailable.") from None

    @app.post("/api/visitors")
    def record_visit(body: VisitRequest):
        try:
            return JSONResponse({"visitors": counter.visit(str(body.visit_id))},
                                headers={"Cache-Control": "no-store"})
        except Exception:
            raise HTTPException(503, "Visitor count is temporarily unavailable.") from None

    @app.get("/")
    def homepage():
        return FileResponse(
            ROOT / "static" / "index.html",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                **no_referrer_headers,
            },
        )

    @app.get("/health")
    def health():
        return {
            "status": "ready" if engine is not None else "not_loaded",
            "model_loaded": engine is not None,
            "image_model_loaded": image_runtime is not None or image_service is not None,
            "model": MODEL_ID, "revision": MODEL_REVISION,
            "gpu_allocation": "on_demand",
            "max_context_tokens": MAX_CONTEXT, "max_new_tokens": MAX_NEW_TOKENS,
        }

    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    return app


if __name__ == "__main__":
    configure_logging()
    # Decoupled startup: load conversational LLM first
    runtime = load_runtime()

    # Preload CPU ONNX intent classifier (Umranz/intent-classifier)
    try:
        from chat_core import get_intent_classifier
        LOGGER.info("Preloading CPU ONNXIntentClassifier (Umranz/intent-classifier)...")
        get_intent_classifier().initialize()
    except Exception as exc:
        LOGGER.warning("ONNXIntentClassifier preload notice: %s", exc)

    # Primary image runtime initialization defaulting to MOSS-Image-SFT
    provider = os.environ.get("IMAGE_PROVIDER", "moss").strip().lower()
    try:
        LOGGER.info("Preloading image runtime with primary provider '%s'...", provider)
        image_runtime = load_image_runtime(provider_name=provider)
    except Exception as err:
        LOGGER.warning(
            "Non-blocking image runtime load failed (%s): %s. Chat core starting normally.",
            provider,
            err,
        )
        image_runtime = None

    app = create_app(engine=runtime, image_service=image_runtime)
    app.launch(
        server_name="0.0.0.0", server_port=7860, share=False,
        run_history=False, show_error=False, ssr_mode=False,
        blocked_paths=[str(ROOT)],
    )
