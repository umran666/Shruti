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
const MAX_IMAGE_BLOBS = 20;
const EMPTY_IMAGE_INTENT = Object.freeze({
  intent: 'none',
  is_explicit: false,
  scene: '',
  is_followup: false,
  is_selfie: false,
});
const PHOTO_INTENT_CMD_REGEX = /^\s*\/(?:selfie|imagine|photo|pic)\b/i;
const PHOTO_INTENT_CUE_REGEX = /\b(?:photo\w*|selfie\w*|pics?|picx|photu|pictures?|snaps?|portraits?|tasveer\w*|tasvir\w*|photograph\w*|images?|look(?:ing)?\s+like|(?:how|what)\s+(?:do\s+)?you\s+look|face|chehra|dress\w*|saree\w*|sari\w*|lehenga\w*|choli\w*|kurti\w*|outfit\w*|cloth\w*|lingerie|bikini\w*|nude\w*|naked|topless|undress\w*|strip\w*|bra|panties|boob\w*|breast\w*|tits|cleavage|nipples|dikha\w*|bhej\w*|chahiye|dekhn\w*)\b/i;
const PHOTO_FOLLOWUP_CUE_REGEX = /\b(?:where(?:'s| is)|show\s+(?:(?:it\s+)?to\s+me|me(?:\s+it)?)|send\s+it|let\s+me\s+see|still\s+waiting|i(?:'m| am)\s+waiting|waiting)\b/i;

const blobCache = new Map();
const activeCardUrls = new Set();
const memoriesUrls = new Set();
const pendingDownloadUrls = new Set();
let currentLightboxUrl = '';
let currentLightboxItem = null;
let memoriesOpen = false;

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

function revokeObjectUrl(url) {
  if (url && typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
    URL.revokeObjectURL(url);
  }
}

function revokeMemoriesUrls() {
  memoriesUrls.forEach(revokeObjectUrl);
  memoriesUrls.clear();
}

function revokeAllImageUrls() {
  activeCardUrls.forEach(revokeObjectUrl);
  activeCardUrls.clear();
  revokeMemoriesUrls();
  pendingDownloadUrls.forEach(revokeObjectUrl);
  pendingDownloadUrls.clear();
  if (currentLightboxUrl) {
    revokeObjectUrl(currentLightboxUrl);
    currentLightboxUrl = '';
  }
  currentLightboxItem = null;
  blobCache.clear();
}

function cacheImageBlob(imageId, blob, mimeType) {
  if (!imageId || !blob) return;
  if (blobCache.has(imageId)) blobCache.delete(imageId);
  while (blobCache.size >= MAX_IMAGE_BLOBS) {
    const oldestKey = blobCache.keys().next().value;
    blobCache.delete(oldestKey);
  }
  blobCache.set(imageId, { blob, mimeType });
}

function extractQueryToken(rawUrl) {
  if (typeof rawUrl !== 'string') return '';
  const qIdx = rawUrl.indexOf('?');
  if (qIdx === -1) return '';
  const query = rawUrl.slice(qIdx + 1).split('#')[0];
  if (typeof URLSearchParams !== 'undefined') {
    const params = new URLSearchParams(query);
    return (params.get('token') || params.get('session') || '').trim();
  }
  for (const pair of query.split('&')) {
    const [k, v = ''] = pair.split('=');
    if (k === 'token' || k === 'session') return decodeURIComponent(v.replace(/\+/g, ' ')).trim();
  }
  return '';
}

async function fetchAuthorizedImageBlob(data) {
  if (!data || typeof data !== 'object') {
    throw new Error('Invalid photo response');
  }
  const rawUrl = typeof data.url === 'string' ? data.url.trim() : '';
  const isViewUrl = /^\/api\/image\/view\//i.test(rawUrl);
  const viewPathname = isViewUrl ? rawUrl.split(/[?#]/)[0] : '';
  const explicitId = typeof data.image_id === 'string' ? data.image_id.trim() : '';
  const pathSegment = isViewUrl ? viewPathname.replace(/^\/api\/image\/view\//i, '').split('/')[0] : '';
  let decodedPathId = pathSegment;
  try {
    decodedPathId = decodeURIComponent(pathSegment);
  } catch { /* keep raw path segment */ }
  const imageId = explicitId || decodedPathId;
  const token = (typeof data.token === 'string' ? data.token.trim() : '') || extractQueryToken(rawUrl);

  if (isViewUrl || (imageId && token)) {
    if (!imageId || !token) {
      throw new Error('Missing capability token for private image');
    }
    const viewPath = explicitId ? `/api/image/view/${encodeURIComponent(explicitId)}` : viewPathname;
    const res = await fetch(viewPath, {
      method: 'GET',
      headers: { Authorization: `Bearer ${token}` },
      referrerPolicy: 'no-referrer',
    });
    if (!res || !res.ok) {
      throw new Error(`Authorized image fetch failed (${res?.status || 'network'})`);
    }
    const blob = await res.blob();
    const mimeType = (blob && blob.type) || res.headers?.get?.('Content-Type') || 'image/webp';
    cacheImageBlob(imageId, blob, mimeType);
    const blobUrl = URL.createObjectURL(blob);
    return { blobUrl, imageId, externalUrl: '', mimeType };
  }

  if (!rawUrl) {
    throw new Error('Invalid photo response');
  }

  return {
    blobUrl: '',
    imageId: imageId || `ext_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    externalUrl: rawUrl,
    mimeType: '',
  };
}

function hasPhotoIntentCue(message, history = null) {
  if (typeof message !== 'string') return false;
  const clean = message.trim();
  if (!clean) return false;
  if (PHOTO_INTENT_CMD_REGEX.test(clean) || PHOTO_INTENT_CUE_REGEX.test(clean)) {
    return true;
  }
  if (Array.isArray(history) && PHOTO_FOLLOWUP_CUE_REGEX.test(clean)) {
    const userMsgs = history
      .filter(t => t && t.role === 'user' && typeof t.content === 'string')
      .map(t => t.content);
    for (let i = userMsgs.length - 1; i >= Math.max(0, userMsgs.length - 4); i--) {
      if (PHOTO_INTENT_CMD_REGEX.test(userMsgs[i]) || PHOTO_INTENT_CUE_REGEX.test(userMsgs[i])) {
        return true;
      }
    }
  }
  return false;
}

async function classifyUserImageIntent(message, history = null, { force = false } = {}) {
  if (typeof message !== 'string') return { ...EMPTY_IMAGE_INTENT };
  const clean = message.trim();
  if (!clean || (!force && !hasPhotoIntentCue(clean, history))) {
    return { ...EMPTY_IMAGE_INTENT };
  }

  const trimmedHistory = Array.isArray(history) ? history.slice(-8) : [];
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  let timeoutId = null;
  if (controller) {
    timeoutId = setTimeout(() => controller.abort(), 5000);
  }

  try {
    const fetchOptions = {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: clean, history: trimmedHistory }),
      referrerPolicy: 'no-referrer',
    };
    if (controller) fetchOptions.signal = controller.signal;
    const res = await fetch('/api/image/intent', fetchOptions);
    if (!res || !res.ok) return { ...EMPTY_IMAGE_INTENT };
    const data = await res.json();
    if (!data || typeof data !== 'object' || typeof data.is_explicit !== 'boolean') {
      return { ...EMPTY_IMAGE_INTENT };
    }
    return {
      intent: typeof data.intent === 'string' ? data.intent : (data.is_explicit ? 'explicit_scene' : 'none'),
      is_explicit: data.is_explicit === true,
      scene: typeof data.scene === 'string' ? data.scene : '',
      is_followup: Boolean(data.is_followup),
      is_selfie: Boolean(data.is_selfie),
    };
  } catch {
    return { ...EMPTY_IMAGE_INTENT };
  } finally {
    if (timeoutId !== null) clearTimeout(timeoutId);
  }
}

async function resolveAndDispatchPhoto(turn, historyBefore, turnEpoch, forceIntentCheck = false) {
  const userIntent = await classifyUserImageIntent(turn.message, historyBefore, { force: forceIntentCheck });
  if (state.epoch !== turnEpoch) return;
  if (userIntent.is_explicit !== true) return;
  const resolvedScene = userIntent.scene || (userIntent.is_selfie ? 'candid smartphone selfie' : 'candid portrait');
  const requestId = turn.requestId || ((typeof crypto !== 'undefined' && crypto.randomUUID)
    ? crypto.randomUUID()
    : (`req_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`));
  void addPhotoMessage(resolvedScene, requestId, userIntent.is_selfie, null, turn.message);
}

function finishTurn(turn, keepPartial = false) {
  if (!isCurrent(turn)) return;
  if (turn.reply.trim()) {
    const historyBefore = state.history.slice();
    const turnEpoch = state.epoch;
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

    const isSelfieFallback = /selfie/i.test(turn.message) || /selfie/i.test(photoMatch?.[0] || '');
    const historyContent = cleanedReply || (photoMatch
      ? (isSelfieFallback ? 'Here is a selfie for you! 💕' : 'Here is a photo for you! 💕')
      : '💕');
    state.history.push({ role: 'user', content: turn.message }, { role: 'assistant', content: historyContent });
    // Bound model context to the backend's 50 complete-pair limit.
    if (state.history.length > 100) state.history.splice(0, state.history.length - 100);
    if (keepPartial && turn.assistant) turn.assistant.wrapper.dataset.stopped = 'true';

    // Strict on-demand image generation rule:
    // Images are dispatched ONLY after server /api/image/intent confirms explicit request.
    const serverAck = /(?:taking|snapping) (?:that photo|a (?:sweet )?selfie|a photo)/i.test(turn.reply);
    if (!keepPartial && (hasPhotoIntentCue(turn.message, historyBefore) || serverAck)) {
      void resolveAndDispatchPhoto(turn, historyBefore, turnEpoch, serverAck);
    }
  } else {
    removeTurn(turn);
  }
  state.active = null;
  updateControls();
  chatInput.focus();
}

function createShimmerElement(text) {
  const shimmer = document.createElement('div');
  shimmer.classList.add('photo-shimmer');
  const spinner = document.createElement('span');
  spinner.classList.add('photo-shimmer-spinner');
  spinner.textContent = '📸';
  const label = document.createElement('span');
  label.textContent = text;
  shimmer.appendChild(spinner);
  shimmer.appendChild(label);
  return shimmer;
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

    shimmer = createShimmerElement(`Shruti is taking a ${isSelfie ? 'selfie' : 'photo'} for you… 💕`);
    card.appendChild(shimmer);

    wrapper.appendChild(card);
    chatMessages.appendChild(wrapper);
    revealMessage(wrapper, 'left');
    scrollToBottom(true);
  } else {
    if (card._objectUrl) {
      revokeObjectUrl(card._objectUrl);
      activeCardUrls.delete(card._objectUrl);
      card._objectUrl = '';
    }
    shimmer = createShimmerElement(`Shruti is retrying your ${isSelfie ? 'selfie' : 'photo'}… 💕`);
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
        referrerPolicy: 'no-referrer',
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
    if (!data || (!data.url && !(data.image_id && data.token))) {
      throw new Error('Invalid photo response');
    }

    const loaded = await fetchAuthorizedImageBlob(data);
    if (state.epoch !== currentEpoch) {
      if (loaded.blobUrl) revokeObjectUrl(loaded.blobUrl);
      if (loaded.imageId && !loaded.externalUrl) blobCache.delete(loaded.imageId);
      return;
    }

    if (card._objectUrl) {
      revokeObjectUrl(card._objectUrl);
      activeCardUrls.delete(card._objectUrl);
      card._objectUrl = '';
    }

    const galleryItem = {
      id: Date.now(),
      imageId: loaded.imageId,
      caption: data.caption || 'Shruti 💕',
      externalUrl: loaded.externalUrl || '',
    };

    card.replaceChildren();
    const img = document.createElement('img');
    img.referrerPolicy = 'no-referrer';
    if (loaded.blobUrl) {
      card._objectUrl = loaded.blobUrl;
      activeCardUrls.add(loaded.blobUrl);
      img.src = loaded.blobUrl;
    } else {
      img.src = loaded.externalUrl;
    }
    img.alt = data.caption || "Shruti's photo";
    img.classList.add('photo-img');
    img.addEventListener('click', () => openLightbox(galleryItem));
    card.appendChild(img);

    const footer = document.createElement('div');
    footer.classList.add('photo-card-footer');
    const captionSpan = document.createElement('span');
    captionSpan.textContent = galleryItem.caption;
    const hintSpan = document.createElement('span');
    hintSpan.classList.add('photo-view-hint');
    hintSpan.textContent = '🔍 View';
    hintSpan.addEventListener('click', () => openLightbox(galleryItem));

    footer.appendChild(captionSpan);
    footer.appendChild(hintSpan);
    card.appendChild(footer);

    while (state.gallery.length >= MAX_IMAGE_BLOBS) {
      state.gallery.shift();
    }
    state.gallery.push(galleryItem);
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

function openLightbox(item) {
  if (!lightboxModal || !item) return;
  if (currentLightboxUrl) {
    revokeObjectUrl(currentLightboxUrl);
    currentLightboxUrl = '';
  }
  let displayUrl = '';
  if (item.imageId && blobCache.has(item.imageId)) {
    const cached = blobCache.get(item.imageId);
    currentLightboxUrl = URL.createObjectURL(cached.blob);
    displayUrl = currentLightboxUrl;
  } else if (item.externalUrl) {
    displayUrl = item.externalUrl;
  }
  if (!displayUrl) return;
  currentLightboxItem = item;
  if (lightboxImg) {
    lightboxImg.referrerPolicy = 'no-referrer';
    lightboxImg.src = displayUrl;
  }
  if (lightboxCaption) lightboxCaption.textContent = item.caption || '';
  if (lightboxDownload) lightboxDownload.href = '#';
  lightboxModal.hidden = false;
  lightboxModal.setAttribute('aria-hidden', 'false');
}

function closeLightbox() {
  if (!lightboxModal) return;
  lightboxModal.hidden = true;
  lightboxModal.setAttribute('aria-hidden', 'true');
  if (lightboxImg) lightboxImg.src = '';
  if (lightboxDownload) lightboxDownload.href = '#';
  if (currentLightboxUrl) {
    revokeObjectUrl(currentLightboxUrl);
    currentLightboxUrl = '';
  }
  currentLightboxItem = null;
}

function handleLightboxDownload(event) {
  event?.preventDefault?.();
  if (!currentLightboxItem) return;
  const cached = currentLightboxItem.imageId ? blobCache.get(currentLightboxItem.imageId) : null;
  if (cached?.blob) {
    const ext = /jpeg|jpg/i.test(cached.mimeType || cached.blob.type || '') ? 'jpg' : 'webp';
    const tempUrl = URL.createObjectURL(cached.blob);
    const anchor = document.createElement('a');
    anchor.href = tempUrl;
    anchor.download = `shruti_photo.${ext}`;
    anchor.style.display = 'none';
    document.body?.appendChild?.(anchor);
    anchor.click?.();
    anchor.remove?.();
    pendingDownloadUrls.add(tempUrl);
    setTimeout(() => {
      pendingDownloadUrls.delete(tempUrl);
      revokeObjectUrl(tempUrl);
    }, 0);
    return;
  }
  if (currentLightboxItem.externalUrl) {
    const anchor = document.createElement('a');
    anchor.href = currentLightboxItem.externalUrl;
    anchor.referrerPolicy = 'no-referrer';
    anchor.download = 'shruti_photo.jpg';
    anchor.style.display = 'none';
    document.body?.appendChild?.(anchor);
    anchor.click?.();
    anchor.remove?.();
  }
}

function openMemories() {
  if (!memoriesDrawer) return;
  memoriesOpen = true;
  memoriesDrawer.hidden = false;
  memoriesDrawer.setAttribute('aria-hidden', 'false');
  updateMemoriesUI();
}

function closeMemories() {
  revokeMemoriesUrls();
  memoriesOpen = false;
  if (memoriesGrid) memoriesGrid.replaceChildren();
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
  revokeMemoriesUrls();
  if (!memoriesOpen) {
    memoriesGrid.replaceChildren();
    return;
  }
  if (state.gallery.length === 0) {
    const empty = document.createElement('p');
    empty.classList.add('memories-empty');
    empty.textContent = 'No photos yet. Ask Shruti for a selfie or tap 📸 to share a moment!';
    memoriesGrid.replaceChildren(empty);
    return;
  }
  memoriesGrid.replaceChildren();
  state.gallery.forEach(item => {
    let thumbUrl = '';
    const cached = item.imageId ? blobCache.get(item.imageId) : null;
    if (cached?.blob) {
      thumbUrl = URL.createObjectURL(cached.blob);
      memoriesUrls.add(thumbUrl);
    } else if (item.externalUrl) {
      thumbUrl = item.externalUrl;
    }
    if (!thumbUrl) return;
    const thumb = document.createElement('div');
    thumb.classList.add('memories-thumb');
    thumb.title = item.caption;
    const img = document.createElement('img');
    img.referrerPolicy = 'no-referrer';
    img.src = thumbUrl;
    img.alt = item.caption;
    thumb.appendChild(img);
    thumb.addEventListener('click', () => openLightbox(item));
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
  closeLightbox();
  closeMemories();
  revokeAllImageUrls();
  updateMemoriesUI();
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
  if (lightboxDownload) lightboxDownload.addEventListener('click', handleLightboxDownload);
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
