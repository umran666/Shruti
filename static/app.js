// The model runs on the server. Conversation history lives only in this tab.
const CLIENT_MODULE = 'https://cdn.jsdelivr.net/npm/@gradio/client@2.7.2/dist/index.min.js';
const state = {
  userName: '', currentScreen: 'welcome', history: [], active: null,
  connection: null, latestTurn: null, epoch: 0, welcoming: false,
  welcomeTimers: new Set(), cancellations: new Set(), screenAnimation: null,
  followOutput: true, gallery: [],
  sessionId: (typeof crypto !== 'undefined' && crypto.randomUUID) ? crypto.randomUUID() : ('sess_' + Math.random().toString(36).slice(2, 10)),
  turnCount: 0
};
const screens = {
  welcome: document.getElementById('screen-welcome'),
  chat: document.getElementById('screen-chat')
};
const nameInput = document.getElementById('name-input');
const nameForm = document.getElementById('name-form');
const nameBtn = document.getElementById('name-btn');
const chatMessages = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const sendBtn = document.getElementById('send-btn');
const stopBtn = document.getElementById('stop-btn');
const photoBtn = document.getElementById('photo-btn');
const galleryBtn = document.getElementById('gallery-btn');
const galleryCount = document.getElementById('gallery-count');
const lightboxModal = document.getElementById('lightbox-modal');
const lightboxImg = document.getElementById('lightbox-img');
const lightboxCaption = document.getElementById('lightbox-caption');
const lightboxClose = document.getElementById('lightbox-close');
const lightboxBackdrop = document.getElementById('lightbox-backdrop');
const lightboxDownload = document.getElementById('lightbox-download');
const memoriesDrawer = document.getElementById('memories-drawer');
const memoriesBackdrop = document.getElementById('memories-backdrop');
const memoriesClose = document.getElementById('memories-close');
const memoriesGrid = document.getElementById('memories-grid');
const modelStatus = document.getElementById('model-status');
const PHOTO_CUE_REGEX = /\[(?:PHOTO|SELFIE):\s*([^\]]+)\]|<(?:photo|selfie):\s*([^>]+)>/i;
const PHOTO_CUE_GLOBAL_REGEX = /\[(?:PHOTO|SELFIE):\s*[^\]]+\]|<(?:photo|selfie):\s*[^>]+>/gi;
const USER_PHOTO_INTENT_REGEX = /\b(?:photo|selfie|picture|pic|snap)\b/i;

function cleanAssistantText(text) {
  if (typeof text !== 'string') return '';
  return text
    .replace(PHOTO_CUE_GLOBAL_REGEX, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/ +([,.\?!:;])/g, '$1')
    .replace(/ *(\r?\n) */g, '$1')
    .replace(/(\r?\n){3,}/g, '$1$1')
    .trim();
}
let scrollRequest = null;
let lastScrollTop = 0;

function setStatus(message, kind = 'ready') {
  modelStatus.textContent = message;
  modelStatus.dataset.state = kind;
}

function updateControls() {
  const busy = state.active !== null;
  sendBtn.disabled = busy;
  stopBtn.disabled = !busy;
  stopBtn.hidden = !busy;
  if (photoBtn) photoBtn.disabled = busy;
  chatInput.setAttribute('aria-busy', String(busy));
}

function goToScreen(target, instant = false) {
  state.screenAnimation?.cancel();
  stopAmbientParticles();
  Object.entries(screens).forEach(([name, screen]) => {
    screen.style.display = name === target ? 'flex' : 'none';
    screen.style.opacity = name === target ? '1' : '0';
    screen.style.transform = 'scale(1)';
  });
  state.currentScreen = target;
  if (!instant && screens[target].animate) {
    state.screenAnimation = screens[target].animate(
      [{ opacity: 0, transform: 'scale(1.03)' }, { opacity: 1, transform: 'scale(1)' }],
      { duration: 450, easing: 'ease' }
    );
  }
  startAmbientParticles(`screen-${target}`);
  (target === 'welcome' ? nameInput : chatInput).focus();
}

function welcomeLater(callback, delay) {
  const epoch = state.epoch;
  const timer = setTimeout(() => {
    state.welcomeTimers.delete(timer);
    if (state.epoch === epoch) callback();
  }, delay);
  state.welcomeTimers.add(timer);
}

function cancelWelcome() {
  state.welcomeTimers.forEach(clearTimeout);
  state.welcomeTimers.clear();
  cancelWelcomeEffects();
}

function handleNameSubmit(event) {
  event.preventDefault();
  if (state.welcoming || state.currentScreen !== 'welcome') return;
  const name = nameInput.value.trim();
  if (!name || name.length > 30) { nameInput.focus(); return; }
  state.welcoming = true;
  nameBtn.disabled = true;
  state.userName = name;
  welcomeHeartBurst();
  welcomeLater(() => {
    goToScreen('chat');
    welcomeLater(() => {
      // This local welcome is deliberately excluded from model history.
      const welcome = addMessage(`Hi ${state.userName}! 💕 What would you like to talk about?`, 'assistant');
      welcome.wrapper.dataset.kind = 'welcome';
    }, 600);
  }, 900);
}

function addMessage(text, role) {
  const wrapper = document.createElement('div');
  wrapper.classList.add('message-wrapper', role === 'user' ? 'user-wrapper' : 'bot-wrapper');
  wrapper.dataset.role = role;
  if (role === 'assistant') {
    const avatar = document.createElement('div');
    avatar.classList.add('bot-avatar-dot');
    avatar.setAttribute('aria-hidden', 'true');
    const img = document.createElement('img');
    img.src = '/static/Shruti.jpeg';
    img.alt = '';
    img.classList.add('avatar-img');
    avatar.appendChild(img);
    wrapper.appendChild(avatar);
  }
  const bubble = document.createElement('div');
  bubble.classList.add('message-bubble', role === 'user' ? 'user-bubble' : 'bot-bubble');
  bubble.textContent = text;
  wrapper.appendChild(bubble);
  chatMessages.appendChild(wrapper);
  revealMessage(wrapper, role === 'user' ? 'right' : 'left');
  scrollToBottom(role === 'user');
  return { wrapper, bubble };
}

function trackScrollPosition() {
  const top = chatMessages.scrollTop;
  const nearBottom = chatMessages.scrollHeight - chatMessages.clientHeight - top <= 80;
  if (nearBottom) state.followOutput = true;
  // Content can grow before our own scroll event is delivered. Only upward
  // movement away from the bottom means the reader has left the latest reply.
  else if (top < lastScrollTop - 1) state.followOutput = false;
  lastScrollTop = top;
}

function scrollToBottom(force = false) {
  if (force) {
    state.followOutput = true;
    lastScrollTop = chatMessages.scrollTop;
  }
  if (!state.followOutput || scrollRequest !== null) return;
  const request = { epoch: state.epoch };
  scrollRequest = request;
  requestAnimationFrame(() => {
    if (scrollRequest !== request) return;
    scrollRequest = null;
    if (request.epoch !== state.epoch || state.currentScreen !== 'chat') return;
    trackScrollPosition();
    if (!state.followOutput) return;
    chatMessages.scrollTo({ top: chatMessages.scrollHeight, behavior: 'instant' });
    lastScrollTop = chatMessages.scrollTop;
  });
}

async function connectModel() {
  if (!state.connection) {
    const connection = import(CLIENT_MODULE).then(({ Client }) => Client.connect(location.origin, {
      events: ['data', 'status'], record_history: false
    }));
    state.connection = connection;
    // A failed attempt must never poison a later retry.
    connection.catch(() => {
      if (state.connection === connection) state.connection = null;
    });
  }
  return state.connection;
}

function isCurrent(turn) {
  return state.active === turn && state.epoch === turn.epoch;
}

function closeConnectionWhenSettled(connection) {
  // Closing aborts /queue/join; first let accepted calls obtain IDs and cancel.
  const cancellations = Promise.all([...state.cancellations]);
  connection?.then(async client => {
    await cancellations;
    client.close();
  }).catch(() => {});
}

function removeTurn(turn) {
  turn.user.wrapper.remove();
  turn.assistant?.wrapper.remove();
}

function classifyUserImageIntent(message, history = null) {
  if (typeof message !== 'string') return { is_explicit: false, scene: '', is_selfie: false };
  const clean = message.trim();
  if (!clean) return { is_explicit: false, scene: '', is_selfie: false };
  if (/^\s*\/selfie\b/i.test(clean)) return { is_explicit: true, scene: 'sweet candid selfie', is_selfie: true };
  const cmdImagine = /^\s*\/(?:imagine|photo|pic)\s*(.*)/i.exec(clean);
  if (cmdImagine) return { is_explicit: true, scene: cmdImagine[1].trim() || 'candid portrait', is_selfie: false };

  const text = clean.toLowerCase();
  const photoNegative = /\b(?:don't|dont|do not|no|never|stop) (?:(?:want|need|ask)(?: you)?(?: to)? )?(?:send|sending|take|taking|share|sharing|want)? ?(?:me )?(?:a |your |any )?(?:photo|selfie|picture|pic|snap|tasveer|image)s?\b/i;
  const hindiNegative = /\b(?:mat|nahi|nahin|nai|rehne do|rahne do|rok(?: do)?|roko|band karo|band kar|band kijiye|chhod do|chod do) (?:(?:bhejo|bhejna|bhej|bhejiye|dikhao|dikhana|send karo|send karna|send|share karo|share|lo|lena|chahiye|dekhni|dekhna) )?(?:(?:mujhe|humein|apni|apna|apne|tumhari|teri|meri|koi|kisi|ek|a|your|ur|any) )?(?:photo|selfie|picture|pic|snap|tasveer|tasvir|image)s?\b|\b(?:photo|selfie|picture|pic|snap|tasveer|tasvir|image)s? (?:(?:please|plz|pls|bhi|to|ab|bhejna|bhejo|bhej|bhejiye|lena|lo|dikhao|dikhana|send karna|send karo|send|share) )*(?:mat|nahi|nahin|nai|rehne do|rahne do|band karo|band kar|band kijiye|rok(?: do)?|roko|chhod do|chod do)\b|\b(?:photo|selfie|picture|pic|snap|tasveer|tasvir|image)s? (?:.*?\b)?(?:bhejo|bhejna|bhej|bhejiye|dikhao|dikhana|lo|lena|send karo|send karna|send|share|karo|karna) (?:mat|nahi|nahin|nai)\b|\bna (?:bhejo|bhejna|bhej|bhejiye|dikhao|dikhana|lo|lena|send karo|send karna|send|share|karo|karna) (?:.*?\b)?(?:photo|selfie|picture|pic|snap|tasveer|tasvir|image)s?\b|\b(?:photo|selfie|picture|pic|snap|tasveer|tasvir|image)s? (?:.*?\b)?na (?:bhejo|bhejna|bhej|bhejiye|dikhao|dikhana|lo|lena|send karo|send karna|send|share|karo|karna)\b|\b(?:apni|apna|apne|tumhari|teri|meri|mujhe|ek|koi) (?:photo|selfie|picture|pic|snap|tasveer|tasvir|image)s? (?:(?:please|plz|pls|bhi|to|ab) )?(?:mat|nahi|nahin|nai)\b/i;
  if (photoNegative.test(text) || hindiNegative.test(text)) {
    return { is_explicit: false, scene: '', is_selfie: false };
  }

  const followupPatterns = [
    /\bwhere(?:'s| is) (?:the |my )?(?:photo|selfie|picture|pic|image|portrait)\b/i,
    /^\s*(?:please )?show (?:(?:it )?to me|me(?: it)?)(?: please)?[.!? ]*$/i,
    /^\s*(?:please )?send it(?: to me)?(?: please)?[.!? ]*$/i,
    /^\s*(?:please )?let me see(?: it)?(?: please)?[.!? ]*$/i,
    /^\s*(?:i(?:'m| am)|still) waiting(?: for (?:it|the (?:photo|selfie|pic|portrait)))?[.!? ]*$/i,
  ];
  if (Array.isArray(history) && followupPatterns.some(p => p.test(text))) {
    const userMsgs = history.filter(t => t.role === 'user').map(t => t.content);
    for (let i = userMsgs.length - 1; i >= Math.max(0, userMsgs.length - 4); i--) {
      const past = classifyUserImageIntent(userMsgs[i], null);
      if (past.is_explicit && !past.is_followup) {
        let isSelfie = past.is_selfie;
        if (/\bselfie\b/i.test(text)) isSelfie = true;
        else if (/\bportrait\b/i.test(text)) isSelfie = false;
        return { is_explicit: true, scene: past.scene, is_followup: true, is_selfie: isSelfie };
      }
    }
  }

  const sceneMatch = /\b(?:show me|send me|take|share|give me) (?:(?:a|an|your|ur) )?(?:selfie(?:\s+(?:picture|photo|pic))?|photo|picture|pic|portrait|image)s?(?:\s+of\s+(?:you|yourself|urself|yours|shruti))? ((?:in|at|on|under|with|wearing|drinking|eating|doing|to|standing|sitting|lying|kneeling|reclining|posing|holding) .+)/i.exec(text)
    || /\b(?:(?:a|an|your|ur) )?(?:selfie(?:\s+(?:picture|photo|pic))?|photo|picture|pic|portrait|image)s? of (?:you|yourself|urself|yours|shruti) ((?:in|at|on|under|with|wearing|drinking|eating|doing|to|standing|sitting|lying|kneeling|reclining|posing|holding) .+)/i.exec(text)
    || /\b(?:imagine|generate|draw|create) (?:an? )?(?:selfie(?:\s+(?:picture|photo|pic))?|photo|picture|pic|portrait|image)s?(?:\s+of\s+(?:you|yourself|urself|yours|shruti))? ((?:in|at|on|under|with|wearing|drinking|eating|doing|to|standing|sitting|lying|kneeling|reclining|posing|holding) .+)/i.exec(text)
    || /\b(?:imagine|generate|draw|create) (?:you|yourself|shruti) ((?:in|at|on|under|with|wearing|drinking|eating|doing|to|standing|sitting|lying|kneeling|reclining|posing|holding) .+)/i.exec(text);
  if (sceneMatch) {
    const matchedPrefix = sceneMatch[0].toLowerCase();
    const isSelfie = matchedPrefix.includes('selfie');
    const rawScene = (sceneMatch[1] || sceneMatch[2] || sceneMatch[3] || sceneMatch[4] || '').trim().replace(/[.?! ]+$/, '');
    return { is_explicit: true, scene: rawScene, is_selfie: isSelfie };
  }

  const englishPortrait = /\b(?:generate|draw|create|take|send|give me|show me|share) (?:an? )?(?:portrait) of (?:you|yourself|shruti)\b|\b(?:(?:a|an|one|your|ur|the) )?portrait of (?:you|yourself|urself|shruti)\b|\bportrait (?:please|plz|pls)\b/i;
  if (englishPortrait.test(text)) {
    return { is_explicit: true, scene: 'candid portrait', is_selfie: false };
  }

  const hindiSelfie = /\b(?:apni|apna|tumhari|teri) (?:photo|pic|picture|selfie|tasveer|tasvir)\b|\b(?:ek )?(?:selfie|photo|pic|tasveer) (?:bhejo|bhej|bhejiye|dikhao|send karo|share karo|de do|do|dedo)\b|\bmujhe (?:tumhari|apni) (?:photo|pic|selfie) (?:chahiye|dekhni)\b|\b(?:apni|apna) (?:photo|pic|selfie) (?:dikhao|send karo|bhejo|de do|do)\b|\bek (?:selfie|photo|pic)\b/i;
  const englishSelfie = /\b(?:send|take|snap|share|give me|show me|post) (?:me )?(?:a |your |ur )?(?:photo|selfie|picture|pic|snap|photograph)\b|\b(?:can i see|let me see|wanna see|want to see) (?:a |your |ur )?(?:photo|selfie|picture|pic|face|dress|saree|outfit|clothes|body|boobs|breasts|tits|lingerie)\b|\b(?:what (?:do )?you look like|how (?:do )?you look|see (?:how|what)? ?you look)\b|\b(?:send (?:me )?your (?:pic|photo|selfie|picture)|send a selfie|take a selfie)\b|\b(?:send|give|show|drop|post|share)(?: me)?(?: a| some| your| ur)? nudes?\b|\b(?:take off|remove) (?:your |ur |all )?(?:clothes|outfit|dress|shirt|top|saree|bra|panties)\b|\b(?:get (?:naked|undressed)|undress|strip|naked)\b|\b(?:generate|draw|create) (?:an? )?(?:image|photo|picture|selfie) of (?:you|yourself|shruti)\b|\b(?:(?:a|an|one|your|ur|the) )?(?:selfie(?:\s+(?:picture|photo|pic))?|photo|picture|pic|snap|photograph) of (?:you|yourself|urself|yours|shruti)\b|\b(?:your|ur) (?:selfie|photo|picture|pic|snap)\b|\b(?:selfie|photo|pic) (?:please|plz|pls)\b/i;

  if (englishSelfie.test(text) || hindiSelfie.test(text)) {
    return { is_explicit: true, scene: 'candid smartphone selfie', is_selfie: true };
  }

  return { is_explicit: false, scene: '', is_selfie: false };
}

function finishTurn(turn, keepPartial = false) {
  if (!isCurrent(turn)) return;
  if (turn.reply.trim()) {
    const userIntent = classifyUserImageIntent(turn.message, state.history);
    const photoMatch = PHOTO_CUE_REGEX.exec(turn.reply);
    let cleanedReply = turn.reply;

    if (photoMatch) {
      cleanedReply = cleanAssistantText(turn.reply);
      if (turn.assistant) {
        if (!cleanedReply) {
          turn.assistant.wrapper.remove();
          turn.assistant = null;
        } else {
          turn.assistant.bubble.textContent = cleanedReply;
        }
      }
    }

    const historyContent = cleanedReply || (userIntent.is_explicit
      ? (userIntent.is_selfie ? 'Here is a selfie for you! 💕' : 'Here is a photo for you! 💕')
      : '💕');
    state.history.push({ role: 'user', content: turn.message }, { role: 'assistant', content: historyContent });
    // Bound model context to the backend's 50 complete-pair limit.
    if (state.history.length > 100) state.history.splice(0, state.history.length - 100);
    if (keepPartial && turn.assistant) turn.assistant.wrapper.dataset.stopped = 'true';

    // Strict on-demand image generation rule:
    // Images are generated ONLY when the user explicitly requests one.
    let isPhotoRequested = userIntent.is_explicit;
    let photoScene = userIntent.scene;
    let isSelfie = userIntent.is_selfie;

    // Harmonize with server's instant companion acknowledgement if client regex missed
    if (!isPhotoRequested && /(?:taking|snapping) (?:that photo|a (?:sweet )?selfie|a photo)/i.test(turn.reply)) {
      isPhotoRequested = true;
      isSelfie = /selfie/i.test(turn.reply) || /selfie/i.test(turn.message);
      const matchScene = /taking that photo\s+(?:in\s+|at\s+|under\s+)?([^.]+?)\s+for you/i.exec(turn.reply);
      if (matchScene && matchScene[1]) {
        photoScene = matchScene[1].trim();
      }
    }

    if (isPhotoRequested && !keepPartial) {
      const resolvedScene = photoScene || (isSelfie ? 'candid smartphone selfie' : 'candid portrait');
      const requestId = turn.requestId || ((typeof crypto !== 'undefined' && crypto.randomUUID)
        ? crypto.randomUUID()
        : (`req_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`));
      void addPhotoMessage(resolvedScene, requestId, isSelfie, null, turn.message);
    }
  } else {
    removeTurn(turn);
  }
  state.active = null;
  updateControls();
  chatInput.focus();
}

async function addPhotoMessage(scene, requestId = '', isSelfie = true, existingCard = null, originalInstruction = '') {
  const currentEpoch = state.epoch;
  let card = existingCard;
  let shimmer = null;

  if (!card) {
    const wrapper = document.createElement('div');
    wrapper.classList.add('message-wrapper', 'bot-wrapper');
    wrapper.dataset.role = 'assistant';
    wrapper.dataset.type = 'photo';

    const avatar = document.createElement('div');
    avatar.classList.add('bot-avatar-dot');
    avatar.setAttribute('aria-hidden', 'true');
    const lastMsg = chatMessages.lastElementChild;
    if (lastMsg && lastMsg.classList && lastMsg.classList.contains('bot-wrapper')) {
      avatar.classList.add('avatar-grouped');
    }
    const avatarImg = document.createElement('img');
    avatarImg.src = '/static/Shruti.jpeg';
    avatarImg.alt = '';
    avatarImg.classList.add('avatar-img');
    avatar.appendChild(avatarImg);
    wrapper.appendChild(avatar);

    card = document.createElement('div');
    card.classList.add('photo-card');

    shimmer = document.createElement('div');
    shimmer.classList.add('photo-shimmer');
    shimmer.innerHTML = `<span class="photo-shimmer-spinner">📸</span><span>Shruti is taking a ${isSelfie ? 'selfie' : 'photo'} for you… 💕</span>`;
    card.appendChild(shimmer);

    wrapper.appendChild(card);
    chatMessages.appendChild(wrapper);
    revealMessage(wrapper, 'left');
    scrollToBottom(true);
  } else {
    shimmer = document.createElement('div');
    shimmer.classList.add('photo-shimmer');
    shimmer.innerHTML = `<span class="photo-shimmer-spinner">📸</span><span>Shruti is retrying your ${isSelfie ? 'selfie' : 'photo'}… 💕</span>`;
    card.replaceChildren(shimmer);
  }

  try {
    let data = null;
    try {
      // Prefer @gradio/client so Hugging Face Spaces iframe negotiates ZeroGPU quota headers cleanly.
      const client = await connectModel();
      const job = await client.submit('/generate_image', {
        scene,
        original_user_instruction: originalInstruction || scene,
        user_name: state.userName,
        request_id: requestId,
        is_selfie: isSelfie,
        session_id: state.sessionId
      });
      for await (const event of job) {
        if (state.epoch !== currentEpoch) return;
        if (event.type === 'status' && (event.stage === 'error' || event.success === false)) {
          throw new Error(typeof event.message === 'string' ? event.message : 'Photo generation failed');
        }
        if (event.type === 'data') {
          data = event.data?.[0] || null;
        }
      }
    } catch (gradioErr) {
      // Only fall back to REST /api/image when Gradio client or endpoint is unavailable (e.g. non-Gradio host).
      const msg = gradioErr instanceof Error ? gradioErr.message : String(gradioErr || '');
      if (/ZeroGPU|quota|runs limit|Rate limit/i.test(msg)) {
        throw gradioErr;
      }
      const res = await fetch('/api/image', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scene,
          original_user_instruction: originalInstruction || scene,
          user_name: state.userName,
          request_id: requestId,
          session_id: state.sessionId,
          is_selfie: isSelfie
        })
      });
      if (state.epoch !== currentEpoch) return;
      if (!res.ok) {
        let detail = 'Photo generation failed';
        try {
          const errJson = await res.json();
          if (errJson?.detail) detail = errJson.detail;
        } catch {}
        throw new Error(detail);
      }
      data = await res.json();
    }
    if (state.epoch !== currentEpoch) return;
    if (!data || !data.url) throw new Error('Invalid photo response');

    card.replaceChildren();
    const img = document.createElement('img');
    img.src = data.url;
    img.alt = data.caption || "Shruti's photo";
    img.classList.add('photo-img');
    img.addEventListener('click', () => openLightbox(data.url, data.caption));
    card.appendChild(img);

    const footer = document.createElement('div');
    footer.classList.add('photo-card-footer');
    const captionSpan = document.createElement('span');
    captionSpan.textContent = data.caption || 'Shruti 💕';
    const hintSpan = document.createElement('span');
    hintSpan.classList.add('photo-view-hint');
    hintSpan.textContent = '🔍 View';
    hintSpan.addEventListener('click', () => openLightbox(data.url, data.caption));

    footer.appendChild(captionSpan);
    footer.appendChild(hintSpan);
    card.appendChild(footer);

    state.gallery.push({ id: Date.now(), url: data.url, caption: data.caption || 'Shruti 💕' });
    updateMemoriesUI();
    scrollToBottom(true);
  } catch (err) {
    if (state.epoch !== currentEpoch) return;
    console.warn('Could not generate image:', err);
    card.replaceChildren();
    const errBox = document.createElement('div');
    errBox.style.padding = '14px';
    errBox.style.color = '#ff99aa';
    errBox.style.fontSize = '0.85rem';
    const rawMsg = err instanceof Error ? err.message : '';
    const errText = /ZeroGPU|quota|runs limit/i.test(rawMsg)
      ? 'ZeroGPU quota exceeded. Sign in to Hugging Face or retry later. '
      : 'Photo generation took too long or was interrupted. ';
    const msgSpan = document.createElement('span');
    msgSpan.textContent = errText;
    errBox.appendChild(msgSpan);
    const retryBtn = document.createElement('button');
    retryBtn.textContent = 'Tap to retry 💕';
    retryBtn.style.background = 'none';
    retryBtn.style.border = '1px solid #ff99aa';
    retryBtn.style.color = '#ff99aa';
    retryBtn.style.borderRadius = '12px';
    retryBtn.style.padding = '4px 8px';
    retryBtn.style.cursor = 'pointer';
    retryBtn.style.marginLeft = '8px';
    retryBtn.addEventListener('click', () => {
      void addPhotoMessage(scene, requestId, isSelfie, card, originalInstruction);
    });
    errBox.appendChild(retryBtn);
    card.appendChild(errBox);
  }
}

function openLightbox(url, caption) {
  if (!lightboxModal) return;
  lightboxImg.src = url;
  lightboxCaption.textContent = caption || '';
  lightboxDownload.href = url;
  lightboxModal.hidden = false;
  lightboxModal.setAttribute('aria-hidden', 'false');
}

function closeLightbox() {
  if (!lightboxModal) return;
  lightboxModal.hidden = true;
  lightboxModal.setAttribute('aria-hidden', 'true');
  lightboxImg.src = '';
}

function openMemories() {
  if (!memoriesDrawer) return;
  memoriesDrawer.hidden = false;
  memoriesDrawer.setAttribute('aria-hidden', 'false');
}

function closeMemories() {
  if (!memoriesDrawer) return;
  memoriesDrawer.hidden = true;
  memoriesDrawer.setAttribute('aria-hidden', 'true');
}

function updateMemoriesUI() {
  if (galleryCount) {
    galleryCount.textContent = String(state.gallery.length);
    galleryCount.hidden = state.gallery.length === 0;
  }
  if (!memoriesGrid) return;
  if (state.gallery.length === 0) {
    memoriesGrid.innerHTML = '<p class="memories-empty">No photos yet. Ask Shruti for a selfie or tap 📸 to share a moment!</p>';
    return;
  }
  memoriesGrid.replaceChildren();
  state.gallery.forEach(item => {
    const thumb = document.createElement('div');
    thumb.classList.add('memories-thumb');
    thumb.title = item.caption;
    const img = document.createElement('img');
    img.src = item.url;
    img.alt = item.caption;
    thumb.appendChild(img);
    thumb.addEventListener('click', () => openLightbox(item.url, item.caption));
    memoriesGrid.appendChild(thumb);
  });
}

function cancelJob(turn) {
  if (turn.cancellation) return turn.cancellation;
  const cancellation = (async () => {
    try {
      // Reset can arrive while connecting or while submit() is still resolving.
      await turn.submissionReady;
      if (!turn.job) return;
      // In client 2.7.2 cancel() does not settle a pending iterator.next().
      await turn.job.return?.();
      // Wait for /queue/join so cancellation includes the accepted event ID.
      await turn.job.wait_for_id?.();
      await turn.job.cancel();
    } catch (error) {
      console.warn('Server cancellation was not confirmed:', error);
      if (state.epoch === turn.epoch && state.latestTurn === turn && !state.active) {
        setStatus('Stopped locally. Server cancellation could not be confirmed.', 'error');
      }
    }
  })();
  turn.cancellation = cancellation;
  state.cancellations.add(cancellation);
  cancellation.finally(() => state.cancellations.delete(cancellation));
  return cancellation;
}

function stopGeneration() {
  const turn = state.active;
  if (!turn) return;
  finishTurn(turn, true);
  setStatus(turn.reply.trim() ? 'Stopped. Your partial reply has been kept.' : 'Stopped. Ready for a new message.');
  void cancelJob(turn);
}

async function sendMessage(text) {
  const message = text.trim();
  if (!message || state.active || state.currentScreen !== 'chat') return;
  if (message.length > 500) { setStatus('Keep your message within 500 characters.', 'error'); return; }
  // Avoid a delayed welcome appearing in the middle of a streamed reply.
  cancelWelcome();
  let settleSubmission;
  const submissionReady = new Promise(resolve => { settleSubmission = resolve; });
  const requestId = (typeof crypto !== 'undefined' && crypto.randomUUID)
    ? crypto.randomUUID()
    : (`req_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`);
  const turn = {
    epoch: state.epoch, message, requestId, user: addMessage(message, 'user'),
    assistant: null, reply: '', job: null, submissionReady, cancellation: null
  };
  state.active = turn;
  state.latestTurn = turn;
  updateControls();
  heartBurst(sendBtn);
  chatInput.value = '';
  chatInput.style.height = 'auto';
  setStatus('Connecting to the model…', 'connecting');
  try {
    const client = await connectModel();
    if (!isCurrent(turn)) return;
    setStatus('Queued. Waiting for the model…', 'queued');
    // Await also supports client releases that return this iterable asynchronously.
    const job = await client.submit('/chat', {
      message, user_name: state.userName, history: state.history.map(item => ({ ...item }))
    });
    turn.job = job;
    settleSubmission();
    if (!isCurrent(turn)) { await cancelJob(turn); return; }
    for await (const event of job) {
      if (!isCurrent(turn)) return;
      if (event.type === 'status') {
        if (event.stage === 'error' || event.success === false) {
          throw new Error(typeof event.message === 'string' ? event.message : 'The model could not complete this reply.');
        }
        if (event.stage === 'pending') {
          const position = Number.isInteger(event.position) ? ` Position ${event.position + 1}.` : '';
          setStatus(`Queued. Waiting for the model…${position}`, 'queued');
        } else if (event.stage === 'generating' || event.stage === 'streaming') {
          setStatus('Generating a reply…', 'generating');
        }
      } else if (event.type === 'data') {
        const reply = event.data?.[0];
        if (typeof reply !== 'string') throw new Error('The model returned an unexpected response.');
        // Gradio supplies the whole reply so far, not an incremental token.
        turn.reply = reply;
        if (!turn.assistant && reply) turn.assistant = addMessage(reply, 'assistant');
        if (turn.assistant) turn.assistant.bubble.textContent = reply;
        setStatus('Generating a reply…', 'generating');
        scrollToBottom();
      }
    }
    if (!isCurrent(turn)) return;
    if (!turn.reply.trim()) throw new Error('The model returned an empty reply. Please try again.');
    finishTurn(turn);
    setStatus('Ready · This chat stays in this tab.');
  } catch (error) {
    if (!isCurrent(turn)) return;
    removeTurn(turn);
    state.active = null;
    // Reconnect on the next send after transport or server failures.
    const failedConnection = state.connection;
    state.connection = null;
    closeConnectionWhenSettled(failedConnection);
    updateControls();
    if (!chatInput.value) chatInput.value = message;
    setStatus(`Could not get a reply. ${error instanceof Error ? error.message : 'Please try again.'}`, 'error');
    chatInput.focus();
  } finally {
    // Also release cancellation after stale connects and submission failures.
    settleSubmission();
  }
}

function handleReset() {
  const turn = state.active;
  state.epoch += 1;
  scrollRequest = null;
  lastScrollTop = 0;
  state.followOutput = true;
  state.active = null;
  state.latestTurn = null;
  if (turn) void cancelJob(turn);
  const oldConnection = state.connection;
  state.connection = null;
  // Reset immediately; close the old connection after submission cancellation.
  closeConnectionWhenSettled(oldConnection);
  cancelWelcome();
  state.history = [];
  state.gallery = [];
  updateMemoriesUI();
  closeLightbox();
  closeMemories();
  state.userName = '';
  state.welcoming = false;
  chatMessages.replaceChildren();
  chatInput.value = '';
  chatInput.style.height = 'auto';
  nameInput.value = '';
  nameBtn.disabled = false;
  updateControls();
  setStatus('Ready to connect · This chat stays in this tab.');
  goToScreen('welcome');
}

function init() {
  // Clear the name left by the old frontend; new chats use memory only.
  try { localStorage.removeItem('lovey_username'); } catch { /* Storage may be blocked. */ }
  nameForm.addEventListener('submit', handleNameSubmit);
  sendBtn.addEventListener('click', () => void sendMessage(chatInput.value));
  stopBtn.addEventListener('click', stopGeneration);
  document.getElementById('menu-reset').addEventListener('click', handleReset);
  chatMessages.addEventListener('scroll', trackScrollPosition, { passive: true });
  chatInput.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      void sendMessage(chatInput.value);
    }
  });
  chatInput.addEventListener('input', () => {
    chatInput.style.height = 'auto';
    chatInput.style.height = `${Math.min(chatInput.scrollHeight, 120)}px`;
  });
  attachInputGlow(chatInput);
  attachInputGlow(nameInput);
  document.querySelectorAll('.shimmer-btn').forEach(button => {
    button.addEventListener('mouseenter', () => addShimmer(button));
  });
  if (photoBtn) {
    photoBtn.addEventListener('click', () => {
      if (!state.active && state.currentScreen === 'chat') {
        void sendMessage('Can you take a selfie for me? 💕');
      }
    });
  }
  if (galleryBtn) galleryBtn.addEventListener('click', openMemories);
  if (memoriesClose) memoriesClose.addEventListener('click', closeMemories);
  if (memoriesBackdrop) memoriesBackdrop.addEventListener('click', closeMemories);
  if (lightboxClose) lightboxClose.addEventListener('click', closeLightbox);
  if (lightboxBackdrop) lightboxBackdrop.addEventListener('click', closeLightbox);
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      closeLightbox();
      closeMemories();
    }
  });
  updateControls();
  goToScreen('welcome', true);
}

document.addEventListener('DOMContentLoaded', init);
