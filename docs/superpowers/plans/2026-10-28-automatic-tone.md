# Automatic Tone Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Match casual, affectionate, playful, and romantic user tone automatically,
with non-graphic responses and natural de-escalation.

**Architecture:** Select a tone from the validated current user message and at most
three recent user turns. Add its guidance inside the existing single system prompt.
The browser/API, model revision, queue, and dependencies remain unchanged.

**Tech Stack:** Python, existing native Transformers inference, Gradio/FastAPI.

**Spec:** `docs/superpowers/specs/2026-10-28-automatic-tone-design.md`

## Global Constraints

- Pinned model revision `357f92045a5cef5aa71b875e8f17e64bff37f320`.
- One initial system message; exact persona and introduction example preserved.
- No explicit sexual generation, new service, global chat state, or API change.
- Private existing ZeroGPU deployment only.

## Review Focus

- Stop/negated romantic requests must de-escalate.
- Quoted/code/metalinguistic cues must not trigger romance.
- Assistant messages must not determine user intent.
- Neutral task changes and New Chat must reset tone.
- Trimming must not leave an inherited tone whose source was removed.

## Task 1: Tone selection and prompt integration

**Files:** modify `chat_core.py`; add `tests/test_tone.py`; update
`tests/test_chat_core.py`, `README.md`, and `VERIFICATION.md`.

**Interfaces:** `select_tone(message: str, history: list[dict]) -> str` returns
`casual`, `affectionate`, `playful`, or `romantic`. It is pure and does not mutate
history. Existing `validate_conversation` and `prepare_prompt` signatures stay.

- [x] Write and observe failing tests for selection, isolation, de-escalation,
  follow-ups, and prompt integration.
- [x] Implement cue selection and per-tone non-graphic guidance in `chat_core.py`.
- [x] Recompute inherited tone from retained history after whole-turn trimming.
- [x] Run Python suite, frontend lifecycle suite, Ruff, and whitespace checks.
- [x] Independently review the final diff and fix concrete findings.
- [x] Publish the existing private ZeroGPU Space; verify source, health, and live
  ordinary-to-romantic-to-ordinary conversation behavior.
- [x] Record observed evidence and limitations and stage the reviewed changes.
