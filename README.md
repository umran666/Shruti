---
title: Shruti Soft Chat
emoji: "🌸"
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 6.31.0
app_file: server.py
python_version: 3.10.13
fullWidth: true
models:
  - Umranz/Shruti-Soft-2.6b
  - SG161222/Realistic_Vision_V5.1_noVAE
  - KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF
---

# Shruti Soft Chat

Shruti is a streaming AI companion with a custom browser interface and the native
merged [Umranz/Shruti-Soft-2.6b](https://huggingface.co/Umranz/Shruti-Soft-2.6b)
model. Model and tokenizer downloads use revision
`357f92045a5cef5aa71b875e8f17e64bff37f320`. The loader isolates merged model files
from adapters, uses Transformers' native LFM2 implementation with
`trust_remote_code=False`, and loads safetensors in BF16 with SDPA attention.

Try the public [Shruti Soft Chat Space](https://huggingface.co/spaces/Umranz/Shruti-Soft-Chat),
running on free ZeroGPU hardware (`zero-a10g`). The model weights are available at
[Umranz/Shruti-Soft-2.6b](https://huggingface.co/Umranz/Shruti-Soft-2.6b).
This is an experimental companion demo. Replies, self-identification, and model
provenance answers can be inconsistent; this is not a production readiness claim.

## How it works

`server.py` imports `spaces` before PyTorch or Transformers, loads the model onto
CUDA during startup, and serves `static/` through `gradio.Server`, which also
provides FastAPI routes. GPU inference runs inside
`@spaces.GPU(size="large", duration=60)`. One generation runs at a time; the native
generation worker is stopped and joined before its model lock is released.

The frontend connects to the same origin using `@gradio/client` 2.7.2. Its named
Gradio API is `/chat`, with named arguments `message`, `user_name`, and `history`.
`history` contains previous complete messages alternating between
`{"role": "user", "content": "..."}` and
`{"role": "assistant", "content": "..."}`. Each streaming value contains the
accumulated reply; clients replace the current reply instead of appending each
value. The former `POST /api/chat` endpoint is not used.

Conversation history stays in the current tab's memory, with at most 50 complete
user/assistant pairs. It is sent to the server for each generation; there is no
conversation database. Refreshing or choosing **New Chat** clears it. **Stop**
cancels the current request and retains any partial reply.

The Visitors box counts total page loads since tracking was enabled, not unique
people or currently online users. Refreshes, bots, and test visits can count;
New Chat does not. A private Hugging Face dataset stores the aggregate and up to
512 recent random page IDs for retry deduplication (older IDs remain in repository
history). No chat text, names, or IP addresses are stored by this counter.
The backend uses the Space secret `HF_VISITOR_TOKEN` to update
`Umranz/Shruti-Soft-Chat-Stats`; the token never enters frontend assets.
Counts survive Space restarts, update in visible tabs roughly every minute,
and depend on Hub availability/rate limits. This is a lightweight pilot counter,
not an abuse-resistant analytics system. Unavailable counts display a dash.

Messages accept up to 500 characters and display names up to 30 characters.
`chat_core.py` applies the pinned tokenizer's chat template and checks the exact
serialized token count. It removes the oldest complete turns until input plus
output fits the 4,096-token budget. Generation reserves 256 new tokens, with
temperature 0.75, top-p 0.9, and repetition penalty 1.05. The generation deadline
is 45 seconds within the 60-second GPU allocation request.

Tone adapts automatically between casual, affectionate, playful, and romantic
conversation using the current user message. Short affirmations can inherit tone
from up to three recent user turns. A stop request or neutral topic change returns
to casual. Quotes, code, and assistant messages do not trigger romantic tone.
This is limited English/Hinglish cue matching rather than general emotion
recognition. Tone is recomputed from retained history after token-budget trimming;
there is no global tone state, and New Chat resets it with the conversation.
Romantic guidance stays non-graphic. Model compliance still requires evaluation.

The server prompt limits Shruti to personal conversation, emotional support,
everyday experiences, and non-graphic romance. It instructs her to warmly redirect
coding, homework, factual Q&A, translation, research, and work deliverables while
still listening to feelings about work or study. This restriction applies across
all tones and remains best effort; there is no separate intent classifier.

Long replies use bounded rounded corners and wrap inside the transcript. Streaming
follows the newest reply while the reader is near the bottom; scrolling upward
allows reading older messages. Sending a new message resumes following.

## In-chat image generation and memories

Shruti can share in-character selfies and photos of her day during conversation.
Generation is triggered naturally when requested (e.g. "send me a selfie", "show me what you're doing")
or via the **📸** camera button in the input bar.

- **Modular Backend & Identity Consistency**: Photo prompts blend Shruti's canonical visual
  profile (matching her avatar) with the active conversation context. The engine supports
  Realistic Vision V5.1 (SD 1.5), FLUX.2 [klein] 4B, Z-Image-Turbo, or custom external endpoints,
  configured via `IMAGE_PROVIDER`, `IMAGE_API_KEY`, `IMAGE_API_URL`, and `IMAGE_MODEL_ID`.
  A high-availability cloud fallback ensures photos generate smoothly even when external keys are omitted.
- **Hardware Isolation**: Image generation runs asynchronously outside of ZeroGPU allocation,
  ensuring Shruti's text conversation remains fast, uninterrupted, and free of VRAM contention.
- **Interactive UI**: Photos appear inline with an animated shimmer loading state, support
  a fullscreen click-to-zoom Lightbox modal with download, and are saved to a session
  **Memories** gallery drawer that clears on New Chat.

## Run locally

Real inference requires a compatible NVIDIA GPU and CUDA-enabled PyTorch. A
CPU-only machine can run isolated tests and the explicit integration fixture.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

Open [localhost:7860](http://localhost:7860). Startup downloads the pinned merged
model into the Hugging Face cache; it requires network access, several gigabytes
of disk space, and sufficient GPU memory. `/health` reports model loading and the
pinned revision. It does not prove that a ZeroGPU allocation succeeds.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
node tests/frontend-lifecycle.mjs
```

For browser/API integration without downloading or running the model:

```powershell
.\.venv\Scripts\python.exe tests/local_server.py
```

This separate fixture deliberately returns test responses and accepts
`fixture:error` to exercise errors. It is never a production fallback and is
excluded from deployment. Passing these checks does not establish native model
quality, CUDA operation, or deployed ZeroGPU behavior. Deployment pins are in
`requirements.txt`; tests using a different local Torch version must be reported
separately from the deployed Torch 2.9.1 runtime.

## Publish on free ZeroGPU

Authenticate locally with `hf auth login` as `Umranz`. Keep credentials in the
standard Hugging Face credential store. The deployment script checks identity,
hardware, visibility, and slot usage before any write. Its default is read-only:

```powershell
.\.venv\Scripts\python.exe scripts/deploy.py --check-only
.\.venv\Scripts\python.exe scripts/deploy.py --publish
```

Publishing creates a missing Space directly with `private=False`,
`space_sdk="gradio"`, and `space_hardware="zero-a10g"`. An existing target must
already be public, use Gradio, and request ZeroGPU. The script refuses private,
paid, CPU, or other hardware and has no fallback to those options. It uploads
only `server.py`, `inference.py`, `chat_core.py`, `requirements.txt`, `README.md`,
and frontend assets under `static/`. Tests, credentials, caches, and model weights
are excluded. It prints the URL, upload commit, and runtime status; source upload
does not itself mean the build or GPU test passed.

The script checks the account creation timestamp when available and counts
ZeroGPU hardware slots. The Hub's creation response is the final eligibility
check. GPU access uses shared queues and per-user quotas; availability and limits
can change. See the
[ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu).

The app, source files, and health endpoint are public. Hugging Face sign-in may
affect available GPU quota; the browser Gradio client handles its authentication.
No Hugging Face token is embedded in JavaScript. After the build reaches `RUNNING`, verify a native-model streamed
reply, Stop, New Chat, and quota/allocation errors. Build and runtime diagnostics:

```powershell
hf spaces logs Umranz/Shruti-Soft-Chat --build
hf spaces logs Umranz/Shruti-Soft-Chat
```

See [Space visibility](https://huggingface.co/docs/hub/spaces-overview#space-visibility)
and [runtime management](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces).
