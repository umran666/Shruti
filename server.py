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
import inspect
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any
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
from fastapi import HTTPException
from pydantic import BaseModel

from chat_core import (
    MAX_CONTEXT,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    classify_image_intent,
)
from image_backend import (
    CanonicalPhotoRequest,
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


@spaces.GPU(size="large", duration=60)
def generate_on_gpu(message: str, user_name: str, history: list[dict[str, str]]):
    if runtime is None:
        raise RuntimeError("The model is not loaded.")
    yield from runtime.stream(message, user_name, history)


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
    return image_runtime.generate(
        scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id, **kwargs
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


class SharedGPUScheduler:
    """Coordinates text LLM and diffusion image generation under ZeroGPU to prevent overlapping GPU usage."""

    def __init__(self, image_backend=None, gpu_lock: asyncio.Lock | None = None):
        self._gpu_lock = gpu_lock if gpu_lock is not None else asyncio.Lock()
        self.image_backend = image_backend
        self._jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = asyncio.Lock()

    async def register_job(self, request: CanonicalPhotoRequest) -> dict[str, Any]:
        """Register a new photo job in QUEUED state with an associated cancellation event."""
        job_id = request.request_id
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
            "result": None,
            "error": None,
            "task": None,
        }
        async with self._jobs_lock:
            self._jobs[job_id] = record
            if len(self._jobs) > 512:
                for k in list(self._jobs.keys())[:128]:
                    if self._jobs[k]["state"] in (ImageJobState.COMPLETED, ImageJobState.FAILED, ImageJobState.CANCELLED):
                        self._jobs.pop(k, None)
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
                return res
        return None

    async def cancel_job(self, job_id_or_request_id: str) -> dict[str, Any]:
        """Signal cancellation for a queued or running job."""
        clean_id = job_id_or_request_id.strip()
        async with self._jobs_lock:
            record = self._jobs.get(clean_id)
            if not record:
                for r in self._jobs.values():
                    if r.get("request_id") == clean_id:
                        record = r
                        break
            if record:
                record["cancel_event"].set()
                if record["state"] in (ImageJobState.QUEUED, ImageJobState.RUNNING):
                    record["state"] = ImageJobState.CANCELLED
                    record["status"] = ImageJobState.CANCELLED.value
                task = record.get("task")
                if task and not task.done():
                    task.cancel()
                return {
                    "status": ImageJobState.CANCELLED.value,
                    "state": ImageJobState.CANCELLED.value,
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

        async def _execute_job():
            if cancel_event.is_set():
                record["state"] = ImageJobState.CANCELLED
                record["status"] = ImageJobState.CANCELLED.value
                return {
                    "status": ImageJobState.CANCELLED.value,
                    "state": ImageJobState.CANCELLED.value,
                    "job_id": record["job_id"],
                    "request_id": record["request_id"],
                }
            async with self._gpu_lock:
                if cancel_event.is_set():
                    record["state"] = ImageJobState.CANCELLED
                    record["status"] = ImageJobState.CANCELLED.value
                    return {
                        "status": ImageJobState.CANCELLED.value,
                        "state": ImageJobState.CANCELLED.value,
                        "job_id": record["job_id"],
                        "request_id": record["request_id"],
                    }
                record["state"] = ImageJobState.RUNNING
                record["status"] = ImageJobState.RUNNING.value
                record["started_at"] = time.time()
                try:
                    res = await asyncio.to_thread(
                        dispatch_fn,
                        scene=request.original_user_instruction,
                        user_name=request.user_name,
                        request_id=request.request_id,
                        is_selfie=request.is_selfie,
                        session_id=request.session_id,
                        cancel_token=cancel_event,
                    )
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
                    res["job_id"] = record["job_id"]
                    res["status"] = ImageJobState.COMPLETED.value
                    record["result"] = res
                    return res
                except Exception as exc:
                    if cancel_event.is_set():
                        record["state"] = ImageJobState.CANCELLED
                        record["status"] = ImageJobState.CANCELLED.value
                    else:
                        record["state"] = ImageJobState.FAILED
                        record["status"] = ImageJobState.FAILED.value
                        record["error"] = str(exc)
                    raise

        if wait:
            return await _execute_job()
        else:
            task = asyncio.create_task(_execute_job())
            record["task"] = task
            return {
                "status": ImageJobState.QUEUED.value,
                "state": ImageJobState.QUEUED.value,
                "job_id": record["job_id"],
                "request_id": record["request_id"],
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
    rate_limits: dict[str, list[float]] = {}
    rate_lock = asyncio.Lock()
    scheduler = SharedGPUScheduler(image_backend=image_backend, gpu_lock=gpu_gate)

    def _dispatch_image(scene: str = "", user_name: str = "", request_id: str = "", is_selfie: bool | None = None, session_id: str = "", **kwargs: Any):
        if image_runner is not None:
            sig = inspect.signature(image_runner)
            kw = {"scene": scene, "user_name": user_name, "request_id": request_id, "is_selfie": is_selfie, "session_id": session_id}
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()) or "cancel_token" in sig.parameters:
                kw.update(kwargs)
            return image_runner(**{k: v for k, v in kw.items() if k in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())})
        is_prod = bool(os.environ.get("SPACE_ID") or os.environ.get("PRODUCTION", "").lower() == "true" or os.environ.get("SPACES_ZERO_GPU"))
        gpu_kwargs = {k: v for k, v in kwargs.items() if k not in ("cancel_token", "cancellation_token", "cancel_event") and not isinstance(v, (threading.Event, asyncio.Event, asyncio.Lock))}
        if is_prod:
            return generate_image_on_gpu(scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id, **gpu_kwargs)
        if image_runtime is not None and not getattr(image_runtime, "is_mock", False):
            return generate_image_on_gpu(scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id, **gpu_kwargs)
        if hasattr(image_backend, "generate"):
            if is_prod and getattr(image_backend, "is_mock", False):
                raise RuntimeError("Image generation is currently unavailable. Mock generation is disabled in production.")
            sig = inspect.signature(image_backend.generate)
            kw = {"scene": scene, "user_name": user_name}
            if "request_id" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                kw["request_id"] = request_id
            if "session_id" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                kw["session_id"] = session_id
            if "is_selfie" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                kw["is_selfie"] = is_selfie
            for k, v in kwargs.items():
                if k in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    kw[k] = v
            return image_backend.generate(**kw)
        return generate_image_on_gpu(scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id, **kwargs)

    @app.post("/api/image/intent")
    def get_image_intent(body: IntentRequest):
        res = classify_image_intent(body.message, history=body.history)
        return JSONResponse({
            "intent": res.intent,
            "is_explicit": res.is_explicit,
            "scene": res.scene,
            "is_followup": res.is_followup,
            "is_selfie": res.is_selfie,
        }, headers={"Cache-Control": "no-store"})

    @app.get("/api/image/status/{job_id}")
    async def get_image_status(job_id: str, session_id: str = "default"):
        status_info = await scheduler.get_job_status(job_id)
        if status_info is not None:
            return JSONResponse(status_info, headers={"Cache-Control": "no-store"})
        if hasattr(image_backend, "get_request_status"):
            st = image_backend.get_request_status(job_id, session_id)
            return JSONResponse(st, headers={"Cache-Control": "no-store"})
        return JSONResponse({"status": "NOT_FOUND"}, headers={"Cache-Control": "no-store"})

    @app.post("/api/image/cancel/{job_id}")
    async def cancel_image(job_id: str):
        cancel_info = await scheduler.cancel_job(job_id)
        return JSONResponse(cancel_info, headers={"Cache-Control": "no-store"})

    @app.get("/api/image/config")
    def image_config():
        return JSONResponse(image_backend.status, headers={"Cache-Control": "no-store"})

    @app.get("/api/image/view/{image_id}")
    def view_authorized_image(image_id: str, token: str = "", session: str = ""):
        """Authorized private image access: strictly enforces capability-token validation."""
        clean_id = Path(image_id).name
        clean_token = token.strip() or session.strip()
        if hasattr(image_backend, "get_authorized_image"):
            result = image_backend.get_authorized_image(clean_id, clean_token)
            # Support both (path, status) tuple and raw Path for backward compatibility
            if isinstance(result, tuple):
                path, status = result
            else:
                path, status = result, ("ok" if result is not None else "unauthorized")

            if status == "ok" and path is not None and path.is_file():
                return FileResponse(
                    path,
                    media_type="image/webp" if path.suffix == ".webp" else "image/jpeg",
                    headers={"Cache-Control": "private, no-cache"},
                )
            if status == "expired":
                raise HTTPException(404, "This generated image has expired or was removed by container cleanup.")
        raise HTTPException(403, "Access to this generated photo requires a valid capability token.")

    _REFUSAL_TRIGGERS = (
        "cannot generate", "can't generate", "wish i could generate",
        "cannot create visual", "can't create visual", "unable to generate",
        "don't have a picture", "dont have a picture", "don't have a photo",
        "turn around and smile at me", "turn around and smile",
        "i'll snap one right now", "snap one right now",
    )

    @app.api(name="chat", concurrency_limit=1, concurrency_id="gpu_execution", stream_every=0.1)
    # Gradio uses the annotation as the wire output type even for generator endpoints.
    async def chat(message: str, user_name: str, history: list[dict[str, str]]) -> str:
        """Stream a reply; history contains previous complete user/assistant pairs."""
        intent_res = classify_image_intent(message, history=history)
        is_explicit = intent_res.is_explicit
        overridden = False

        if is_explicit:
            raw_scene = (intent_res.scene or "").strip()
            clean_ack_scene = raw_scene.lower().removeprefix("in ").removeprefix("to ").strip()
            if (
                raw_scene
                and raw_scene not in ("candid smartphone selfie", "candid portrait")
                and clean_ack_scene not in ("nude", "naked", "topless", "undress", "undressed", "nudes", "right now", "right now?")
                and len(raw_scene) <= 55
                and not raw_scene.lower().startswith(("to ", "close-up", "full-body"))
            ):
                scene_desc = raw_scene
                if not scene_desc.lower().startswith((
                    "in ", "at ", "on ", "by ", "near ", "inside ", "outside ",
                    "under ", "wearing ", "holding ", "with ", "beside ",
                )):
                    scene_desc = f"in {scene_desc}"
                yield f"I'd love to! Taking that photo {scene_desc} for you right now... 📸✨"
            elif intent_res.is_selfie:
                yield "I'd love to! Taking a sweet selfie for you right now... 📸✨"
            else:
                yield "I'd love to! Taking that photo for you right now... 📸✨"
            return

        yielded_any = False
        async with gpu_gate:
            try:
                iterator = generate(message, user_name, history)
            except Exception:
                if is_explicit:
                    if intent_res.scene and intent_res.scene not in ("candid smartphone selfie", "candid portrait"):
                        yield f"I'd love to! Taking that photo {intent_res.scene} for you right now... 📸💕"
                    elif intent_res.is_selfie:
                        yield "I'd love to! Taking a sweet selfie for you right now... ✨"
                    else:
                        yield "I'd love to! Snapping a photo for you right now... 📸💕"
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
                            if intent_res.scene and intent_res.scene not in ("candid smartphone selfie", "candid portrait"):
                                value = f"I'd love to! Taking that photo {intent_res.scene} for you right now... 📸💕"
                            elif intent_res.is_selfie:
                                value = "I'd love to! Taking a sweet selfie for you right now... ✨"
                            else:
                                value = "I'd love to! Snapping a photo for you right now... 📸💕"
                    yield value
            except (ValueError, TimeoutError) as error:
                raise gr.Error(str(error)) from error
            except Exception:
                if is_explicit and not yielded_any:
                    if intent_res.scene and intent_res.scene not in ("candid smartphone selfie", "candid portrait"):
                        yield f"I'd love to! Taking that photo {intent_res.scene} for you right now... 📸💕"
                    elif intent_res.is_selfie:
                        yield "I'd love to! Taking a sweet selfie for you right now... ✨"
                    else:
                        yield "I'd love to! Snapping a photo for you right now... 📸💕"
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

    async def _run_image_request(body: ImageRequest) -> dict[str, Any]:
        """Shared rate-limited, scheduler-managed image generation helper for Gradio API and REST."""
        now = time.time()
        client_key = body.session_id.strip() or "anonymous"
        async with rate_lock:
            timestamps = [t for t in rate_limits.get(client_key, []) if now - t < 60.0]
            if len(timestamps) >= 5:
                raise HTTPException(429, "Rate limit exceeded. Please wait a moment before requesting another photo.")
            timestamps.append(now)
            rate_limits[client_key] = timestamps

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
                )
            )
        except HTTPException as http_err:
            raise gr.Error(str(http_err.detail)) from http_err
        except Exception as err:
            LOGGER.exception("Gradio image generation failed: %s", err)
            raise gr.Error(f"Image generation failed: {err}") from err

    @app.post("/api/image")
    async def generate_image(body: ImageRequest):
        try:
            result = await _run_image_request(body)
            return JSONResponse(result, headers={"Cache-Control": "no-store"})
        except HTTPException:
            raise
        except Exception as err:
            LOGGER.exception("Image generation failed: %s", err)
            raise HTTPException(503, f"Image generation is temporarily unavailable: {err}") from None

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
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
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
