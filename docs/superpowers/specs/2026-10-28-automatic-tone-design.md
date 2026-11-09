# Automatic conversational tone

The user chose automatic tone matching based on the current conversation.
Implement casual, affectionate, playful, and romantic tones with non-graphic
responses. Graphic sexual generation is outside this implementation.

Use the existing `/chat(message, user_name, history)` interface and pinned model.
Choose tone without a new service, request, UI control, or persistent server
state. The latest user message takes priority. Clear stop requests and new
neutral topics return to casual. Short affirmative/continue messages may inherit
tone from at most the three most recent user turns. Assistant messages, quoted
content, and code do not select romantic tone. Preserve the full original persona
and positive introduction example in one initial system message.

Approaches considered: prompt-only inference is small but difficult to verify;
a second classifier model adds latency/dependencies. Use a small deterministic
cue selector plus explicit response guidance. Cue coverage is limited and must
be described honestly; it is not general emotion recognition.

All decisions are derived from validated per-tab history and the current message.
New Chat naturally resets tone because it clears that history. No mode is stored
globally. Keep token budgeting and whole-turn trimming, streaming, and cancellation.

Verify selection, quoted/code/negated cues, stop and topic changes, recent follow-up
inheritance, assistant isolation, independent conversations, and actual prompt
integration. Run the current Python and frontend lifecycle suites. Redeploy only
to the existing private ZeroGPU Space, verify source/auth/health, and sample live
non-graphic tone transitions without claiming universal model compliance.
