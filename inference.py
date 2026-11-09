"""Pinned merged-model loading and cancellable native generation."""

import logging
import os
import queue
import threading
import time
from pathlib import Path

from chat_core import MAX_NEW_TOKENS, MODEL_ID, MODEL_REVISION, prepare_prompt

LOGGER = logging.getLogger(__name__)
GENERATION_SECONDS = 45
MERGED_FILES = [
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "chat_template.jinja", "model.safetensors.index.json",
    "model-*.safetensors",
]


def load_runtime():
    # server.py imports spaces before this imports any torch/transformers code.
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    merged_dir = cache / "shruti-merged" / MODEL_REVISION
    merged_dir.mkdir(parents=True, exist_ok=True)
    # Isolate merged files from adapters possibly cached in a shared Hub snapshot.
    if any(merged_dir.glob("adapter*")):
        raise RuntimeError("The merged-model directory contains unexpected adapter files.")
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=merged_dir,
                      allow_patterns=MERGED_FILES)
    tokenizer = AutoTokenizer.from_pretrained(
        merged_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        merged_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, trust_remote_code=False, use_safetensors=True)
    if model.config.model_type != "lfm2":
        raise RuntimeError("The pinned model must use the native LFM2 architecture.")
    # ZeroGPU emulates startup placement and supplies a real GPU inside GPU calls.
    model.to("cuda")
    model.eval()
    LOGGER.info("Loaded merged model %s at %s", MODEL_ID, MODEL_REVISION)
    return InferenceRuntime(tokenizer, model)


class InferenceRuntime:
    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model
        self._lock = threading.Lock()

    @property
    def busy(self):
        return self._lock.locked()

    def stream(self, message: str, user_name: str, history: list):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        with self._lock:
            prompt = prepare_prompt(self.tokenizer, message, user_name, history)
            inputs = prompt.inputs.to(self.model.device)
            cancelled = threading.Event()
            deadline = time.monotonic() + GENERATION_SECONDS
            errors = []

            class StopGeneration(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return cancelled.is_set() or time.monotonic() >= deadline

            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True,
                clean_up_tokenization_spaces=False, timeout=0.25)
            options = dict(
                **inputs, streamer=streamer, max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True, temperature=0.75, top_p=0.9, repetition_penalty=1.05,
                use_cache=True, stopping_criteria=StoppingCriteriaList([StopGeneration()]))
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_id is not None:
                options["pad_token_id"] = pad_id

            def generate():
                try:
                    with torch.inference_mode():
                        self.model.generate(**options)
                except BaseException as error:
                    errors.append(error)
                finally:
                    streamer.end()  # Unblock the consumer even on an early native error.

            worker = threading.Thread(target=generate, name="shruti-generation", daemon=True)
            worker.start()
            reply = ""
            timed_out = False
            try:
                while True:
                    if time.monotonic() >= deadline:
                        timed_out = True
                        break
                    try:
                        piece = next(streamer)
                    except queue.Empty:
                        if errors or not worker.is_alive():
                            break
                        # Let Gradio/ZeroGPU close the generator during slow prefill.
                        yield reply
                        continue
                    except StopIteration:
                        break
                    reply += piece
                    yield reply
            finally:
                cancelled.set()
                worker.join()  # Keep the lock until native inference has really exited.
            if errors:
                raise errors[0]
            if timed_out:
                raise TimeoutError("Generation reached its time limit. Please try a shorter conversation.")
