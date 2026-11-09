"""Shruti's custom frontend and FastAPI/Gradio ZeroGPU API."""
# ruff: noqa: I001, E402

# Required before torch, transformers, or inference for ZeroGPU CUDA emulation.
import spaces

import asyncio
import inspect
import logging
import os
import time
from pathlib import Path
from typing import Any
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
from image_backend import load_image_runtime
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


@spaces.GPU(size="large", duration=60)
def generate_image_on_gpu(scene: str, user_name: str, request_id: str = "", is_selfie: bool = True, session_id: str = ""):
    if image_runtime is None:
        raise RuntimeError("The image model is not loaded.")
    return image_runtime.generate(
        scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id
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

    def _dispatch_image(scene: str = "", user_name: str = "", request_id: str = "", is_selfie: bool | None = None, session_id: str = ""):
        if image_runner is not None:
            return image_runner(scene, user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id)
        if image_runtime is not None and not getattr(image_runtime, "is_mock", False):
            return generate_image_on_gpu(scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id)
        if hasattr(image_backend, "generate"):
            is_prod = bool(os.environ.get("SPACE_ID") or os.environ.get("PRODUCTION", "").lower() == "true")
            if is_prod and getattr(image_backend, "is_mock", False):
                raise RuntimeError("Image generation is currently unavailable. Mock generation is disabled in production.")
            sig = inspect.signature(image_backend.generate)
            kwargs = {"scene": scene, "user_name": user_name}
            if "request_id" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                kwargs["request_id"] = request_id
            if "session_id" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                kwargs["session_id"] = session_id
            if "is_selfie" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                kwargs["is_selfie"] = is_selfie
            return image_backend.generate(**kwargs)
        return generate_image_on_gpu(scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id)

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

    @app.get("/api/image/status/{request_id}")
    def get_image_status(request_id: str, session_id: str = "default"):
        if hasattr(image_backend, "get_request_status"):
            st = image_backend.get_request_status(request_id, session_id)
            return JSONResponse(st, headers={"Cache-Control": "no-store"})
        return JSONResponse({"status": "NOT_FOUND"}, headers={"Cache-Control": "no-store"})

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

        async with gpu_gate:
            iterator = generate(message, user_name, history)
            pending = None
            try:
                while True:
                    pending = asyncio.create_task(asyncio.to_thread(_next_item, iterator))
                    done, value = await asyncio.shield(pending)
                    pending = None
                    if done:
                        break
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

    @app.api(name="generate_image", concurrency_limit=1, concurrency_id="gpu_execution")
    async def api_generate_image(
        scene: str = "", user_name: str = "", request_id: str = "", is_selfie: bool | None = None, session_id: str = ""
    ) -> dict:
        """Gradio queue-managed on-demand image generation endpoint."""
        async with gpu_gate:
            return await asyncio.to_thread(
                _dispatch_image,
                scene=scene,
                user_name=user_name,
                request_id=request_id,
                is_selfie=is_selfie,
                session_id=session_id,
            )

    @app.post("/api/image")
    async def generate_image(body: ImageRequest):
        # Server-side rate limiting per session (max 5 requests per 60s)
        now = time.time()
        client_key = body.session_id.strip() or "anonymous"
        async with rate_lock:
            timestamps = [t for t in rate_limits.get(client_key, []) if now - t < 60.0]
            if len(timestamps) >= 5:
                raise HTTPException(429, "Rate limit exceeded. Please wait a moment before requesting another photo.")
            timestamps.append(now)
            rate_limits[client_key] = timestamps

        try:
            async with gpu_gate:
                result = await asyncio.to_thread(
                    _dispatch_image,
                    scene=body.scene,
                    user_name=body.user_name,
                    request_id=body.request_id,
                    is_selfie=body.is_selfie,
                    session_id=body.session_id,
                )
                return JSONResponse(result, headers={"Cache-Control": "no-store"})
        except HTTPException:
            raise
        except Exception as err:
            LOGGER.warning("Image generation failed: %s", err)
            raise HTTPException(503, "Image generation is temporarily unavailable.") from None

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
    # Official ZeroGPU preloading: place both models eagerly on CUDA at startup
    runtime = load_runtime()
    image_runtime = load_image_runtime(provider_name="qwen")
    app = create_app(engine=runtime, image_service=image_runtime)
    app.launch(
        server_name="0.0.0.0", server_port=7860, share=False,
        run_history=False, show_error=False, ssr_mode=False,
        blocked_paths=[str(ROOT)],
    )
