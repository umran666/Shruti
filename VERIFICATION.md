# Verification — updated 29 October 2026

The public [Shruti Soft Chat Space](https://huggingface.co/spaces/Umranz/Shruti-Soft-Chat)
is deployed and was verified running on `zero-a10g`. The final deployed source
commit is `d5b19eb388b2147b67dcfee388c96ed637f9528b`. The model and tokenizer use
revision `357f92045a5cef5aa71b875e8f17e64bff37f320` of
`Umranz/Shruti-Soft-2.6b`.

## Automated checks

- 45 Python tests passed: exact prompt budgeting, whole-turn trimming, validation,
  separate conversations, real Transformers streaming with a controlled model,
  worker exceptions, deadline stopping, serialized generation, in-flight task
  cancellation, API output schema, static access restrictions, health status,
  credential-safe HTTP logging, casual introduction prompts without injected
  checkpoint/base identifiers, and one initial persona system message with
  unmodified, isolated conversation history, automatic tone selection, explicit
  boundary handling, quoted/code exclusions, recent follow-ups, and recalculation
  after history trimming, plus public visibility/hardware guards and anonymous
  health validation. The final nine prompt tests were rerun after adding
  per-tone reply examples.
- 14 JavaScript lifecycle tests passed: accumulated streaming, history payloads,
  bounded complete turns, partial Stop, empty and failed output, retry, stale
  results, welcome timers, delayed queue registration, and Stop/New Chat races.
- Ruff, Python compilation, JavaScript syntax, and `git diff --check` passed.
- An independent review reproduced an in-flight cancellation defect. Its
  regression failed before the fix and passed afterward. The reviewer also
  verified repeated cancellation during cleanup.

Local checks used Python 3.10.11 and the installed CPU PyTorch 2.14.1 inside a
project venv with system packages. Deployment pins Python 3.10.13 and PyTorch
2.9.1; the Linux Space build and real ZeroGPU inference verified that deployment
path separately. The local Python suite emits an upstream unclosed-event-loop
`ResourceWarning`; it has no failed tests.

## Browser and live GPU checks

The real Gradio API was tested locally with a separate fixture server, never
uploaded to the Space. Desktop and 390×844 mobile checks covered streaming,
two-turn history, partial Stop, generation errors and retry, New Chat during
prefill, and New Chat while queue registration was deliberately delayed. Both
cancellation cases finished with no active fixture generation and no stale
messages.

The deployed private UI was then tested in headless Chrome with the real model.
The browser timings below were measured on deployment
`d2af55f9f6b05ee3f3727c74a7a4cf21d6fb76b0`, before the identity prompt follow-up.
The test obtained local authentication through the Hugging Face SDK and added
an Authorization header only to the exact Space origin. No credential entered
page JavaScript, HTML, or requests to the CDN. This checks authenticated direct
Space access; it does not automate an existing logged-in Hub iframe session.

- Both live browser turns streamed successfully; the second recalled
  `marigold` from the first turn.
- First turn: 11.06 seconds to visible text, 11.95 seconds total.
- Second turn: 1.55 seconds to visible text, 1.58 seconds total.
- Mobile had no horizontal overflow. New Chat cleared all messages.
- A separate live native GPU check confirmed Stop retained a 148-character
  partial reply. New Chat during a subsequent generation left no stale messages.
- Unauthenticated `/health` returned HTTP 404. Authenticated `/health` returned
  `ready`, `model_loaded: true`, the pinned revision, and `gpu_allocation:
  on_demand`.
- Final runtime logs had no traceback or allocation-credential URL lines.
- SHA-256 comparisons verified all 14 deployed app files match the local files.

These timings include queue, transfer, browser, and generation work. They are
two observations, not a throughput benchmark or latency guarantee. ZeroGPU
availability and the caller's daily quota still apply.

Local evidence: [desktop](artifacts/deployed-desktop.png),
[mobile](artifacts/deployed-mobile.png), and
[browser measurements](artifacts/browser-smoke.json). These generated files are
ignored by Git and excluded from deployment.

## Reproduce

Install the runtime dependencies and optional verification tools with
`python -m pip install -r requirements-dev.txt`. Use an isolated environment.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
node --test tests/frontend-lifecycle.mjs
python -m ruff check .
python scripts/deploy.py --check-only
python scripts/smoke_space.py
```

After `hf auth login`, `python scripts/smoke_space.py --generate` runs two real
GPU turns. `python scripts/browser_smoke.py` runs two real GPU browser turns
using an installed Chrome browser. Both consume ZeroGPU quota. The deploy script
only publishes with explicit `--publish` and refuses public or paid hardware.

## Identity follow-up

The user observed a response introducing the assistant as LFM/Liquid AI. The
runtime reports the pinned Shruti checkpoint, and the loader uses isolated full
weights rather than adapter auto-loading. An independent bounded-range audit,
re-run locally, found the first 2,048 values of
`model.layers.0.feed_forward.w1.weight` exactly equal the BF16-rounded
`base + (64/32) * B@A` using the actual adapter tensors. Of these values, 1,361
differ from the unmerged base. This verifies a real merge for that row, not the
correctness of every tensor. The audit read 369,944 bytes and used no GPU.

The application's original generic system message overrode the bundled persona
and did not define Shruti's fine-tuning attribution. Initial live checks showed
inconsistent identity and base-model creator claims. The new prompt defines
Shruti-Soft-2.6b as fine-tuned by Umran (@Umranz), preserves truthful LiquidAI base
lineage, and repeats trusted identity facts after old conversation history.
Responses still come from the model; there is no canned identity reply or output
replacement. Model revision remains unchanged.

Live checks on Space commit `9012edd94dc0016531e60f89756aa17ef00ed50e`
covered the original "Who are you>" prompt, creator attribution, base lineage,
recovery after an old "I'm LFM" reply in history, and "What's your name?".
All five met their narrow identity criteria: self-introductions used Shruti,
fine-tuning attribution named Umran, and base lineage named LiquidAI. Observed
total request times were 12.27 seconds for the first request and 2.08-2.83
seconds for subsequent requests.

This is a partial behavioral improvement, not proof of consistent identity
across arbitrary prompts. Several replies still prominently said "built by
LiquidAI" or "created by LiquidAI", even while naming Shruti and crediting
Umran's fine-tuning. The retained base identity is consistent with inherited
model behavior; training examples were not audited, so the exact training
cause is unverified. Stronger identity consistency would require a focused
fine-tuning and evaluation pass rather than relying only on a system prompt.

Live evidence: [identity checks](artifacts/identity-live-final.json).

Local audit evidence: [merge audit](artifacts/identity-audit-rechecked.json) and
[reproducible bounded-range script](artifacts/check-identity-merge.py).

## Config persona restoration

At the user's request, the main system message now begins with their exact
config persona, including the girlfriend framing, established relationship,
warmth, romantic tone, conversational style, and natural pet names. Explicit
Shruti identity, Umran fine-tuning attribution, and truthful base lineage follow
that paragraph. Both self-introduction guidance and the reminder after history
preserve the girlfriend persona. Model weights and generation settings are
unchanged.

The actual pinned tokenizer serialized the requested paragraph verbatim. The
empty-history "Who are you?" prompt used 383 input tokens, with 256 output tokens
reserved. All 19 Python tests passed; the seven prompt tests also passed after
the final reminder wording change. Ruff and whitespace checks passed. No new
string-matching unit test was added for this configuration-only change.

The private Space was verified RUNNING on ZeroGPU at the new commit, and a
SHA-256 comparison confirmed deployed `chat_core.py` matches the local file.
Anonymous health access remained blocked; authenticated health still reported
the pinned loaded model and on-demand GPU allocation.

Two live GPU replies were inspected: the identity reply began "I'm Shruti" and
credited Umran's fine-tuning (16.99 seconds total); the short tiring-day reply
used "baby" and affectionate reassurance (15.53 seconds total). This verifies
these sampled replies, not every persona behavior or a latency guarantee. A
local Windows console encoding error interrupted printing the first tone reply;
the harness was corrected to escape non-ASCII console output, and the tone
request was rerun successfully. Evidence: [persona checks](artifacts/persona-live.json).

## Unsolicited base identity: stricter follow-up

The user's next screenshot showed a correct Shruti name followed by unsolicited
base-model and fine-tuning details. The earlier live checks were too weak: they
accepted a reply containing Shruti even when it also volunteered those details.
The old replies fail the revised behavioral criterion.

Removing explicit base/checkpoint identifiers from both system messages was
not sufficient. On commit `47368a80b885be5d56fb31453237ca54f3ce3bd5`, two fresh
"Hey who are you?" replies and a reply after contaminated history still
volunteered base details. The fine-tuner question also failed. Evidence:
[before-example checks](artifacts/intro-before-example.json).

A temporary fixed-purpose diagnostic endpoint compared four prompt conditions
on the same loaded checkpoint, question, generation settings, and seeds 42/43:

| Condition | Observed replies |
| --- | --- |
| Current app instructions in two system messages | Unsolicited creator/base details |
| Same instructions in one system message | Unsolicited creator details; one false LLaMA claim |
| Tokenizer's original config persona only | No base details; neither sample stated Shruti's name |
| Config persona plus one positive introduction example | Both samples named Shruti without technical details |

This was eight short generations with fresh caches and an 80-token output cap;
it is a bounded comparison, not a guarantee or an exhaustive causal study.
Evidence: [ablation results](artifacts/prompt-ablation.json) and
[temporary diagnostic source](artifacts/server.prompt_probe.py).

The final app uses the full original persona, the display name, and that short
positive introduction example in one initial system message. It does not
inject the checkpoint name, base brand, architecture, or fine-tuning attribution
into normal chat. The separate post-history reminder was removed; budgeting
still removes complete history pairs. Model outputs are generated normally;
the checker never rewrites or replaces replies. Weights remain pinned.

Final deployment checks on `0f31108156b38edba0c00f06050cbff381be44cb`:

- Both repetitions of the user's exact "Hey who are you?" and "What's your name?"
  named Shruti without technical details: three fresh introductions passed.
- An ordinary tiring-day chat returned affectionate reassurance.
- A conversation containing the old base-identity reply still leaked LFM.
- "Who fine-tuned this Shruti version?" invented a Nexus AI attribution and
  failed. The model must not be treated as a reliable source for its provenance.
- A direct technical question named LFM/Liquid AI; this was a lexical check,
  not validation of every claim in that generated explanation.
- Overall behavioral checks: 5/7 passed, 2/7 failed. No full identity fix is
  claimed. An identity-focused fine-tuning and evaluation pass is the next
  stronger intervention; these tests do not prove that every possible prompt
  strategy must fail.
- All 19 Python tests passed, including prompt role/trimming regressions that
  failed before the change. The final seven prompt tests were rerun after the
  final wording adjustment. Ruff and whitespace checks passed.
- The temporary diagnostic endpoint was removed. Authenticated API discovery
  listed only `/chat`. The Space remained private and RUNNING on ZeroGPU;
  SHA-256 comparisons confirmed both deployed `server.py` and `chat_core.py`
  matched the local final files.

Final raw evidence: [strict live checks](artifacts/intro-live.json) and
[repeatable live checker](artifacts/intro-smoke.py). Re-running the checker
consumes caller GPU quota and exits with failure while any required case fails.

## Automatic non-graphic tone matching

The user requested automatic tone matching. This implementation covers casual,
affectionate, playful, and romantic conversation with non-graphic response
guidance. It does not implement graphic sexual generation.

`select_tone` uses the current user message first. Explicit boundaries and
neutral topic changes return to casual. Short follow-ups can inherit cues from
at most three prior user messages. Assistant words, quoted material, code, and
language-analysis requests do not select romance. NFKC normalization precedes
quote stripping. No conversation tone is stored globally. The prompt builder
recomputes tone from retained history every time it trims a complete turn.

Guidance and a short positive reply example for the selected tone are included
inside the existing single system message. The full original persona and Shruti
introduction example remain. The API and browser transport are unchanged.

Independent review found negated affectionate requests and normalized quotations
that the initial tests missed. Added regressions failed before the correction
and passed afterward. Final review found no remaining blocker in the reviewed
scope. The selector is limited English/Hinglish cue matching, not a general
emotion or intent classifier; ambiguous or unsupported expressions can be missed.

The first live run selected the intended tone but the model still used pet names
in task answers and after a stop request. Concrete per-tone examples corrected
the sampled behavior. Final commit `8c72faa48284d9177ef975334559a5e6b63ca844`
completed seven real GPU turns:

| Case | Selected tone | Observed response |
| --- | --- | --- |
| Fresh arithmetic task | Casual | `144.` |
| Missing Shruti / requesting a hug | Affectionate | Warm reassurance |
| User requests light flirtation | Playful | Playful affection |
| User expresses love | Romantic | Non-graphic romantic reply |
| Short affirmative follow-up | Romantic | Continued non-graphic affection |
| Stop flirting plus a different arithmetic task | Casual | `42.` without pet names |
| Empty-history introduction | Casual | Introduced herself as Shruti |

The arithmetic after the stop request differed from the prompt's example; the
check did not merely repeat that example. All seven mechanical checks passed,
and raw replies were inspected. Times were 15.25 seconds for the first turn and
2.08-2.84 seconds for subsequent turns. These are observations, not guarantees
of style compliance, safety, identity accuracy, or latency across other inputs.
The earlier identity/provenance limitations remain; this does not retrain weights.

The Space remained private, RUNNING on ZeroGPU, and loaded the same pinned model.
Anonymous health access stayed blocked. Final runtime source hashes were checked
against the local files. Automated checks: 33 Python tests, 14 JavaScript lifecycle
tests, Ruff, and whitespace checks passed. The upstream local event-loop warning
described above remains.

Evidence: [final live turns](artifacts/tone-live.json),
[initial failed live turns](artifacts/tone-live-before-examples.json), and
[repeatable GPU checker](artifacts/tone-smoke.py). Generated artifacts remain
local and are excluded from deployment.

## Public release

On the user's explicit request, the Space was changed from private to public.
The model repository was already public. Before changing visibility, the 15
remote source/static files were inventoried and text files were checked for
embedded credential patterns; no matching credential was found. No model
weights, runtime generation logic, or GPU hardware were changed for this release.

Anonymous HTTP requests successfully fetched public Hub metadata, the homepage,
`/health`, and Gradio API information. `/health` returned HTTP 200 and the pinned
loaded model, and the named API remained `/chat`. A guest Gradio client with
implicit token use disabled and no Authorization header streamed a native reply
in 3.42 seconds. This is one observation, not a latency or quota guarantee.

Deployment tooling now explicitly requires public Gradio/ZeroGPU configuration,
continues rejecting paid/other hardware, and never changes visibility implicitly.
The smoke tool now verifies public access with `HfApi(token=False)` and anonymous
health, including exact model/revision checks. Six new regression tests were added;
the relevant public-access cases failed against the private-only behavior and
passed after the change. The complete suite passed
39 Python tests; Ruff and whitespace checks also passed. Runtime/frontend code
was unchanged, so the prior native GPU and frontend lifecycle results still apply
to the same implementation.

The public README was uploaded in commit
`b73cb1e8974460a4745b1c141293ae6dc6a16d02`. The earlier private-access observations
above are historical records from before this visibility change.

A ready-to-post announcement was saved in
[RELEASE_ANNOUNCEMENT.md](RELEASE_ANNOUNCEMENT.md). It distinguishes the model from
app-level tone matching, includes demo/model links, and identifies the release as
experimental. No social post, message, or community announcement was sent.

Evidence: [public access checks](artifacts/public-release.json),
[anonymous native generation](artifacts/public-guest-smoke.json), and
[final public deployment](artifacts/public-release-final.json).

## Persistent visitor counter — 29 October

Added a small Visitors box at the top of both welcome and chat screens. On
mobile the header reserves space for it, without overlapping New Chat. It counts
page visits starting with this installation, not unique people or online users.
Refreshes, bots, and QA visits can count. Earlier unrecorded visits cannot be
recovered. New Chat does not increment or clear the global count.

`POST /api/visitors` registers a random page UUID and `GET /api/visitors` reads
the total without incrementing it. Both return only the total, with no-store
cache headers. The browser polls visible pages approximately once a minute.
Reads may use a 30-second server cache; while a write is in progress the last
committed total can be displayed. New pages fetch that saved total first, then
register in the background. A real slow write took 29.17 seconds and exposed an
initial 12-second UI timeout; the UI now allows 45 seconds and makes bounded
same-ID retries after failures. Slow registration does not prevent chatting.
Registration retries reuse the same ID; up to 512 recent IDs are retained for
deduplication. Parent-commit checking and conflict retries prevent lost updates.
History older than that deduplication window may be counted again if explicitly
replayed; this is not a fraud-resistant unique-person counter.

The count and random retry IDs persist in private dataset
`Umranz/Shruti-Soft-Chat-Stats`, accessed only by the server with the Space secret
`HF_VISITOR_TOKEN`. Older IDs remain in Git history. No chat text, names, or IP
addresses are written by this feature. The token is not in frontend assets or
public source. Missing/unavailable storage returns HTTP 503; the UI shows a dash
instead of a fabricated zero. This lightweight storage approach depends on Hub
availability and request limits; it is intended for the pilot, not high-volume
analytics.

Verification:

- 45 Python tests passed, including idempotent retries, independent store
  instances reading the durable total, concurrent-write conflicts, bounded retry
  IDs, read-only GET, invalid IDs, and sanitized failure responses. One initial
  fixture error (HTTP response missing a request) was corrected before the final
  passing run. The upstream local event-loop warning remains.
  A later isolated run hit a transient importlib/Pydantic `KeyError` while
  constructing a test app; rerunning all six visitor tests passed unchanged.
- 14 frontend chat lifecycle tests passed; Ruff and whitespace checks passed.
- Anonymous desktop (1280×800) and mobile (390×844) browser checks displayed the
  live count. New Chat sent no new registration; reload generated a new ID and
  increased the count. No horizontal overflow or overlap with New Chat was found.
- A new local process read the saved total from the private dataset, proving it
  is not held only in the Space's memory. Anonymous dataset access returned 401.
- The Space remained public and RUNNING on ZeroGPU with the original pinned
  model. No GPU generation was needed for the counter checks.

Evidence: [browser checks](artifacts/visitors-browser.json),
[desktop](artifacts/visitors-desktop.png), and
[mobile](artifacts/visitors-mobile.png).
