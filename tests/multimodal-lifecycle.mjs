/**
 * Multimodal & Image Generation frontend lifecycle verification tests (#7, #12).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const __dirname = dirname(fileURLToPath(import.meta.url));
const htmlPath = resolve(__dirname, '../static/index.html');
const jsPath = resolve(__dirname, '../static/app.js');

const htmlContent = readFileSync(htmlPath, 'utf8');
const jsContent = readFileSync(jsPath, 'utf8');

class MockElement {
  constructor(tagName = 'div') {
    this.tagName = tagName.toUpperCase();
    this.children = [];
    this.parent = null;
    this.dataset = {};
    this.style = {};
    this._innerHTML = '';
    this._textContent = '';
    this.listeners = new Map();
    this.hidden = false;
    this.id = '';
    this.src = '';
    this.alt = '';
    this.href = '';
    this.download = '';
    this.referrerPolicy = '';
    this.title = '';
    this.value = '';
    this.disabled = false;
    this.scrollHeight = 600;
    this.scrollTop = 0;
    this.clientHeight = 600;
    this.clickCount = 0;
    const classes = new Set();
    this.classList = {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      contains: (c) => classes.has(c),
    };
    this.attributes = new Map();
  }
  get textContent() { return this._textContent; }
  set textContent(v) { this._textContent = String(v); }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) { this._innerHTML = String(v); }
  get lastElementChild() { return this.children.at(-1) || null; }
  appendChild(child) {
    child.parent = this;
    this.children.push(child);
    return child;
  }
  replaceChildren(...nodes) {
    this.children.forEach(c => { c.parent = null; });
    this.children = [];
    nodes.forEach(n => this.appendChild(n));
  }
  remove() {
    if (this.parent) {
      this.parent.children = this.parent.children.filter(c => c !== this);
      this.parent = null;
    }
  }
  setAttribute(k, v) { this.attributes.set(k, String(v)); this[k] = v; }
  getAttribute(k) { return this.attributes.get(k); }
  addEventListener(type, fn) {
    const list = this.listeners.get(type) || [];
    list.push(fn);
    this.listeners.set(type, list);
  }
  dispatchEvent(evt) {
    const list = this.listeners.get(evt.type) || [];
    list.forEach(fn => fn(evt));
  }
  focus() {}
  scrollTo(options) {
    this.scrollTop = Math.max(0, Math.min(options.top, this.scrollHeight - this.clientHeight));
  }
  animate() { return { cancel() {} }; }
  click() {
    this.clickCount += 1;
    this.dispatchEvent({ type: 'click', preventDefault() {} });
  }
}

class MockBlob {
  constructor(parts = [], options = {}) {
    this.parts = parts;
    this.type = options.type || 'image/webp';
    this.size = parts.reduce((acc, p) => acc + String(p).length, 0);
  }
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((ok, fail) => { resolve = ok; reject = fail; });
  return { promise, resolve, reject };
}

function setupFrontend({ fetchImpl, client } = {}) {
  const elements = new Map();
  const createdElements = [];
  const createdUrls = [];
  const revokedUrls = [];
  const fetchCalls = [];
  const timers = new Map();
  let urlSeq = 0;
  let timerId = 0;
  let uuidSeq = 0;

  const body = new MockElement('body');
  const document = {
    body,
    createElement(tag) {
      const el = new MockElement(tag);
      createdElements.push(el);
      return el;
    },
    getElementById(id) {
      if (!elements.has(id)) {
        const el = new MockElement('div');
        el.id = id;
        if (id === 'lightbox-modal' || id === 'memories-drawer' || id === 'gallery-count') {
          el.hidden = true;
        }
        elements.set(id, el);
      }
      return elements.get(id);
    },
    querySelector(sel) {
      return document.getElementById(sel.replace('#', ''));
    },
    querySelectorAll() { return []; },
    addEventListener() {},
  };

  const mockURL = {
    createObjectURL(blob) {
      const url = `blob:http://localhost:7860/obj-${++urlSeq}`;
      createdUrls.push({ url, blob });
      return url;
    },
    revokeObjectURL(url) {
      revokedUrls.push(url);
    },
  };

  const mockFetch = async (url, options = {}) => {
    fetchCalls.push({ url: String(url), options });
    if (fetchImpl) {
      return fetchImpl(String(url), options);
    }
    throw new Error(`Unexpected fetch: ${url}`);
  };

  const defaultClient = client || {
    submit() {
      throw new Error('Gradio client disabled in test');
    },
    close() {},
  };

  const context = vm.createContext({
    document,
    console,
    location: { origin: 'http://localhost:7860' },
    localStorage: { removeItem() {} },
    Blob: MockBlob,
    URL: mockURL,
    URLSearchParams,
    AbortController,
    fetch: mockFetch,
    crypto: { randomUUID: () => `req-uuid-${++uuidSeq}` },
    setTimeout(callback, delay) {
      const id = ++timerId;
      timers.set(id, { callback, delay });
      return id;
    },
    clearTimeout(id) { timers.delete(id); },
    requestAnimationFrame(callback) { callback(); },
    stopAmbientParticles() {},
    startAmbientParticles() {},
    cancelWelcomeEffects() {},
    welcomeHeartBurst() {},
    revealMessage() {},
    heartBurst() {},
    attachInputGlow() {},
    addShimmer() {},
    fixtureClient: defaultClient,
  });

  vm.runInContext(`${jsContent}
    connectModel = async () => fixtureClient;
    globalThis.exported = {
      state,
      blobCache: typeof blobCache !== 'undefined' ? blobCache : null,
      hasPhotoIntentCue: typeof hasPhotoIntentCue !== 'undefined' ? hasPhotoIntentCue : null,
      classifyUserImageIntent: typeof classifyUserImageIntent !== 'undefined' ? classifyUserImageIntent : null,
      fetchAuthorizedImageBlob: typeof fetchAuthorizedImageBlob !== 'undefined' ? fetchAuthorizedImageBlob : null,
      finishTurn,
      addPhotoMessage,
      openLightbox,
      closeLightbox,
      openMemories,
      closeMemories,
      updateMemoriesUI,
      handleReset,
      sendMessage,
      init,
    };`, context);

  const api = context.exported;
  api.init();
  api.state.currentScreen = 'chat';
  api.state.userName = 'Maya';

  return {
    ...api,
    elements,
    createdElements,
    createdUrls,
    revokedUrls,
    fetchCalls,
    timers,
    flushTimers() {
      for (const [id, entry] of [...timers.entries()]) {
        timers.delete(id);
        entry.callback();
      }
    },
  };
}

function makeChatClient(reply) {
  return {
    calls: [],
    submit(endpoint, payload) {
      this.calls.push({ endpoint, payload });
      if (endpoint === '/generate_image') {
        throw new Error('Gradio endpoint unavailable');
      }
      return (async function* () {
        yield { type: 'data', data: [reply] };
      })();
    },
    close() {},
  };
}

test('HTML includes no-referrer meta + B2 script tag and app.js deletes duplicated intent regexes', () => {
  assert.match(htmlContent, /<meta\s+name="referrer"\s+content="no-referrer"\s*\/?>/i);
  assert.match(htmlContent, /<script\s+src="\/static\/app\.js\?v=20261126-b2"\s+defer><\/script>/i);
  assert.equal(
    /const\s+(?:englishSelfie|hindiNegative|photoNegative|followupPatterns|sceneMatch|englishPortrait|hindiSelfie)\b/.test(jsContent),
    false,
    'Duplicated JS intent regex constants must be deleted from app.js',
  );
  assert.equal(/\.innerHTML\s*=/.test(jsContent), false, 'app.js must avoid raw innerHTML assignment');
});

test('Ordinary messages trigger 0 /api/image/intent fetches and 0 photo cards', async () => {
  const client = makeChatClient("It's been lovely talking to you! 💕");
  const ui = setupFrontend({ client });

  assert.equal(typeof ui.hasPhotoIntentCue, 'function');
  const ordinary = [
    'Hey, how was your day?',
    'Hello Shruti, I love you so much!',
    'You are the most beautiful companion in the world.',
    'You look stunning today, love.',
    'Tell me about your hobbies.',
  ];

  for (const msg of ordinary) {
    assert.equal(ui.hasPhotoIntentCue(msg, []), false, `Expected no cue for: ${msg}`);
    const intent = await ui.classifyUserImageIntent(msg, []);
    assert.equal(intent.is_explicit, false);
  }
  assert.equal(ui.fetchCalls.length, 0);

  await ui.sendMessage('Hey, how was your day?');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ui.fetchCalls.length, 0);
  assert.equal(ui.state.gallery.length, 0);
});

test('Cue messages call POST /api/image/intent, trust server response, and obey ambiguous/negative decisions', async () => {
  const ui = setupFrontend({
    fetchImpl: async (url, options) => {
      if (url === '/api/image/intent') {
        const body = JSON.parse(options.body);
        if (body.message.includes('on a store')) {
          return {
            ok: true,
            json: async () => ({
              intent: 'explicit_selfie',
              is_explicit: true,
              scene: 'in a retail store',
              is_followup: false,
              is_selfie: true,
            }),
          };
        }
        if (body.message === 'photo?') {
          return {
            ok: true,
            json: async () => ({
              intent: 'ambiguous',
              is_explicit: false,
              scene: '',
              is_followup: false,
              is_selfie: false,
            }),
          };
        }
        if (body.message.includes('family vacation')) {
          return {
            ok: true,
            json: async () => ({
              intent: 'none',
              is_explicit: false,
              scene: '',
              is_followup: false,
              is_selfie: false,
            }),
          };
        }
        if (body.message === 'where is the photo?' && body.history.some(t => t.content.includes('red saree'))) {
          return {
            ok: true,
            json: async () => ({
              intent: 'explicit_selfie',
              is_explicit: true,
              scene: 'wearing a red saree',
              is_followup: true,
              is_selfie: true,
            }),
          };
        }
        return {
          ok: true,
          json: async () => ({
            intent: 'none',
            is_explicit: false,
            scene: '',
            is_followup: false,
            is_selfie: false,
          }),
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  const storeIntent = await ui.classifyUserImageIntent('Send me a selfie picture of yours on a store', []);
  assert.equal(storeIntent.is_explicit, true);
  assert.equal(storeIntent.is_selfie, true);
  assert.equal(storeIntent.scene, 'in a retail store');
  assert.equal(ui.fetchCalls.at(-1).url, '/api/image/intent');
  assert.equal(ui.fetchCalls.at(-1).options.referrerPolicy, 'no-referrer');
  assert.ok(ui.fetchCalls.at(-1).options.signal, 'AbortController signal must be passed to /api/image/intent');
  assert.equal(ui.timers.size, 0, 'Timeout timer must be cleared after /api/image/intent settles');

  const ambig = await ui.classifyUserImageIntent('photo?', []);
  assert.equal(ambig.is_explicit, false);
  assert.equal(ambig.intent, 'ambiguous');

  const vacation = await ui.classifyUserImageIntent('I need to print out some photos from my family vacation.', []);
  assert.equal(vacation.is_explicit, false);

  const history = [
    { role: 'user', content: 'selfie of you wearing a red saree' },
    { role: 'assistant', content: 'Coming right up!' },
  ];
  const followup = await ui.classifyUserImageIntent('where is the photo?', history);
  assert.equal(followup.is_explicit, true);
  assert.equal(followup.is_followup, true);
  assert.equal(followup.scene, 'wearing a red saree');

  const noHistFollowup = await ui.classifyUserImageIntent('show me', []);
  assert.equal(noHistFollowup.is_explicit, false);
});

test('/api/image/intent fails closed on HTTP 500, network error, timeout, or malformed JSON', async () => {
  const modes = ['http500', 'reject', 'malformed', 'abort'];
  for (const mode of modes) {
    const ui = setupFrontend({
      fetchImpl: async () => {
        if (mode === 'http500') return { ok: false, status: 500, json: async () => ({}) };
        if (mode === 'reject') throw new Error('Network down');
        if (mode === 'malformed') return { ok: true, json: async () => { throw new SyntaxError('Bad JSON'); } };
        const abortErr = new Error('The operation was aborted');
        abortErr.name = 'AbortError';
        throw abortErr;
      },
      client: makeChatClient("I'd love to! Taking a sweet selfie for you right now... ✨"),
    });

    const res = await ui.classifyUserImageIntent('selfie of you', []);
    assert.equal(res.is_explicit, false, `Mode ${mode} must fail closed`);
    await ui.sendMessage('selfie of you');
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(ui.state.gallery.length, 0, `Mode ${mode} must dispatch 0 photo cards`);
    assert.equal(
      ui.fetchCalls.some(c => c.url === '/api/image'),
      false,
      `Mode ${mode} must not call /api/image`,
    );
  }
});

test('New Chat cancels in-flight async /api/image/intent resolution without adding a photo card', async () => {
  const intentGate = deferred();
  const ui = setupFrontend({
    fetchImpl: async (url) => {
      if (url === '/api/image/intent') return intentGate.promise;
      throw new Error(`Unexpected fetch: ${url}`);
    },
    client: makeChatClient("I'd love to! Taking a sweet selfie for you right now... ✨"),
  });

  await ui.sendMessage('Send me a selfie picture of yours on a store');
  // finishTurn must synchronously clear active turn & push history
  assert.equal(ui.state.active, null);
  assert.equal(ui.state.history.length, 2);

  ui.handleReset();
  assert.equal(ui.state.history.length, 0);

  intentGate.resolve({
    ok: true,
    json: async () => ({
      intent: 'explicit_selfie',
      is_explicit: true,
      scene: 'in a retail store',
      is_followup: false,
      is_selfie: true,
    }),
  });
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(ui.state.gallery.length, 0);
  assert.equal(ui.elements.get('chat-messages').children.length, 0);
  assert.equal(ui.fetchCalls.some(c => c.url === '/api/image'), false);
});

test('Private image loading uses Bearer header without ?token= and enforces 20-cap Blob cache', async () => {
  const ui = setupFrontend({
    fetchImpl: async (url, options) => {
      if (url.startsWith('/api/image/view/')) {
        return {
          ok: true,
          headers: { get: () => 'image/webp' },
          blob: async () => new MockBlob([url, options.headers.Authorization], { type: 'image/webp' }),
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  assert.equal(typeof ui.fetchAuthorizedImageBlob, 'function');
  assert.equal(ui.blobCache?.constructor?.name, 'Map');

  // Stub without top-level token falls back to parsing token= in JS memory without putting ?token= on fetch
  const stubLoaded = await ui.fetchAuthorizedImageBlob({
    url: '/api/image/view/img_stub?token=tok_stub',
    caption: 'Stub photo',
  });
  assert.ok(stubLoaded.blobUrl);
  assert.equal(stubLoaded.imageId, 'img_stub');
  const stubFetch = ui.fetchCalls.at(-1);
  assert.equal(stubFetch.url, '/api/image/view/img_stub');
  assert.equal(stubFetch.url.includes('?token='), false);
  assert.equal(stubFetch.options.headers.Authorization, 'Bearer tok_stub');
  assert.equal(stubFetch.options.referrerPolicy, 'no-referrer');

  // Private view URL lacking token must fail closed
  await assert.rejects(() => ui.fetchAuthorizedImageBlob({ url: '/api/image/view/img_missing_tok' }));

  // External HTTP URL falls back cleanly without Bearer view fetch
  const extCountBefore = ui.fetchCalls.length;
  const extLoaded = await ui.fetchAuthorizedImageBlob({
    url: 'https://cdn.example.com/public.jpg',
    caption: 'External',
  });
  assert.equal(extLoaded.blobUrl, '');
  assert.equal(extLoaded.externalUrl, 'https://cdn.example.com/public.jpg');
  assert.equal(ui.fetchCalls.length, extCountBefore);

  // Fill 21 private images -> blobCache capped at 20, oldest key evicted
  ui.blobCache.clear();
  for (let i = 1; i <= 21; i++) {
    await ui.fetchAuthorizedImageBlob({
      image_id: `img_${i}`,
      token: `tok_${i}`,
      url: `/api/image/view/img_${i}?token=tok_${i}`,
    });
  }
  assert.equal(ui.blobCache.size, 20);
  assert.equal(ui.blobCache.has('img_1'), false, 'Oldest Blob entry img_1 must be evicted on 21st');
  assert.equal(ui.blobCache.has('img_2'), true);
  assert.equal(ui.blobCache.has('img_21'), true);
});

test('Full photo lifecycle: Bearer fetch, ObjectURL revocation on retry/lightbox/memories/download/reset, and 0 ?token= in DOM', async () => {
  let imageCalls = 0;
  let failNextView = false;
  const ui = setupFrontend({
    fetchImpl: async (url, options) => {
      if (url === '/api/image/intent') {
        return {
          ok: true,
          json: async () => ({
            intent: 'explicit_selfie',
            is_explicit: true,
            scene: 'in a retail store',
            is_followup: false,
            is_selfie: true,
          }),
        };
      }
      if (url === '/api/image') {
        imageCalls += 1;
        return {
          ok: true,
          json: async () => ({
            image_id: `img_${imageCalls}`,
            token: `tok_${imageCalls}`,
            url: `/api/image/view/img_${imageCalls}?token=tok_${imageCalls}`,
            caption: `Retail store #${imageCalls}`,
          }),
        };
      }
      if (url.startsWith('/api/image/view/')) {
        if (failNextView) {
          failNextView = false;
          return { ok: false, status: 403 };
        }
        return {
          ok: true,
          headers: { get: () => 'image/webp' },
          blob: async () => new MockBlob([url], { type: 'image/webp' }),
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
    client: makeChatClient("I'd love to! Taking that photo in a retail store for you right now... 📸✨"),
  });

  await ui.sendMessage('Send me a selfie picture of yours on a store');
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));

  // Verify Bearer view request with zero ?token=
  const viewCall = ui.fetchCalls.find(c => c.url === '/api/image/view/img_1');
  assert.ok(viewCall);
  assert.equal(viewCall.options.headers.Authorization, 'Bearer tok_1');
  assert.equal(ui.fetchCalls.some(c => c.url.includes('?token=')), false);

  // Verify gallery metadata stores zero ?token= URLs
  assert.equal(ui.state.gallery.length, 1);
  assert.equal(ui.state.gallery[0].imageId, 'img_1');
  assert.equal('url' in ui.state.gallery[0], false);
  assert.equal(JSON.stringify(ui.state.gallery).includes('token='), false);

  // Verify badge updated and Memories closed => 0 memories ObjectURLs minted yet
  const badge = ui.elements.get('gallery-count');
  assert.equal(badge.textContent, '1');
  assert.equal(badge.hidden, false);
  assert.equal(ui.createdUrls.length, 1);
  const cardUrl1 = ui.createdUrls[0].url;

  // Open Lightbox -> mints fresh ObjectURL; href stays '#'
  const chatWrapper = ui.elements.get('chat-messages').children.find(w => w.dataset.type === 'photo');
  const card = chatWrapper.children.find(c => c.classList.contains('photo-card'));
  const cardImg = card.children.find(c => c.tagName === 'IMG');
  assert.equal(cardImg.src, cardUrl1);
  assert.equal(cardImg.referrerPolicy, 'no-referrer');
  cardImg.click();

  assert.equal(ui.createdUrls.length, 2);
  const lightboxUrl = ui.createdUrls[1].url;
  assert.notEqual(lightboxUrl, cardUrl1);
  assert.equal(ui.elements.get('lightbox-img').src, lightboxUrl);
  assert.equal(ui.elements.get('lightbox-download').href, '#');

  // Click Save -> creates temporary Blob download anchor, clicks, removes, revokes via timer
  ui.elements.get('lightbox-download').click();
  assert.equal(ui.createdUrls.length, 3);
  const downloadUrl = ui.createdUrls[2].url;
  const anchor = ui.createdElements.find(el => el.tagName === 'A' && el.href === downloadUrl);
  assert.ok(anchor, 'Temporary download anchor created with fresh Blob ObjectURL');
  assert.equal(anchor.download, 'shruti_photo.webp');
  assert.equal(anchor.clickCount, 1);
  assert.equal(anchor.parent, null, 'Temporary anchor removed from DOM');
  ui.flushTimers();
  assert.ok(ui.revokedUrls.includes(downloadUrl), 'Temporary download ObjectURL revoked');

  // Close Lightbox -> clears src and revokes lightboxUrl
  ui.closeLightbox();
  assert.equal(ui.elements.get('lightbox-img').src, '');
  assert.ok(ui.revokedUrls.includes(lightboxUrl));

  // Open Memories -> mints thumbnail ObjectURL; Close Memories -> revokes & clears thumbnails; Reopen -> fresh ObjectURL
  ui.openMemories();
  assert.equal(ui.createdUrls.length, 4);
  const memUrl1 = ui.createdUrls[3].url;
  const memoriesGrid = ui.elements.get('memories-grid');
  assert.equal(memoriesGrid.children.length, 1);
  assert.equal(memoriesGrid.children[0].children[0].src, memUrl1);

  ui.closeMemories();
  assert.ok(ui.revokedUrls.includes(memUrl1));
  assert.equal(memoriesGrid.children.length, 0);

  ui.openMemories();
  assert.equal(ui.createdUrls.length, 5);
  const memUrl2 = ui.createdUrls[4].url;
  assert.notEqual(memUrl2, memUrl1);

  // Retry on existing card revokes prior card ObjectURL
  await ui.addPhotoMessage('in a retail store', 'req-retry', true, card, 'retry');
  assert.ok(ui.revokedUrls.includes(cardUrl1));
  const retriedCardImg = card.children.find(c => c.tagName === 'IMG');
  assert.ok(retriedCardImg);
  const cardUrl2 = retriedCardImg.src;
  assert.notEqual(cardUrl2, cardUrl1);
  // Memories was open during update -> memUrl2 was revoked and fresh memUrl(s) minted
  assert.ok(ui.revokedUrls.includes(memUrl2));
  const openMemUrls = memoriesGrid.children.map(t => t.children[0].src);
  assert.equal(openMemUrls.length, 2);

  // Reset revokes all remaining ObjectURLs (active cards + open memories) and clears blobCache + gallery
  ui.handleReset();
  assert.ok(ui.revokedUrls.includes(cardUrl2));
  for (const mUrl of openMemUrls) {
    assert.ok(ui.revokedUrls.includes(mUrl));
  }
  assert.equal(ui.blobCache.size, 0);
  assert.equal(ui.state.gallery.length, 0);
  assert.equal(ui.elements.get('gallery-count').hidden, true);
});

test('Gallery caps at 20 items alongside blobCache and external URL fallback renders & downloads with no-referrer', async () => {
  let seq = 0;
  const ui = setupFrontend({
    fetchImpl: async (url) => {
      if (url === '/api/image') {
        seq += 1;
        if (seq <= 21) {
          return {
            ok: true,
            json: async () => ({
              image_id: `cap_${seq}`,
              token: `tok_${seq}`,
              url: `/api/image/view/cap_${seq}?token=tok_${seq}`,
              caption: `Photo ${seq}`,
            }),
          };
        }
        return {
          ok: true,
          json: async () => ({
            url: 'https://cdn.example.com/fallback.jpg',
            caption: 'External Fallback',
          }),
        };
      }
      if (url.startsWith('/api/image/view/')) {
        return {
          ok: true,
          headers: { get: () => 'image/webp' },
          blob: async () => new MockBlob([url], { type: 'image/webp' }),
        };
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });

  for (let i = 1; i <= 21; i++) {
    await ui.addPhotoMessage('scene', `req_${i}`, true, null, 'photo');
  }
  assert.equal(ui.blobCache.size, 20);
  assert.equal(ui.state.gallery.length, 20);
  assert.equal(ui.state.gallery[0].imageId, 'cap_2');
  assert.equal(ui.state.gallery[19].imageId, 'cap_21');
  assert.equal(ui.elements.get('gallery-count').textContent, '20');

  // 22nd image is external fallback URL (no token)
  const urlsBeforeExt = ui.createdUrls.length;
  await ui.addPhotoMessage('scene', 'req_ext', false, null, 'photo');
  assert.equal(ui.createdUrls.length, urlsBeforeExt, 'External URL must not mint a Blob ObjectURL');
  const extItem = ui.state.gallery.at(-1);
  assert.equal(extItem.externalUrl, 'https://cdn.example.com/fallback.jpg');

  ui.openLightbox(extItem);
  assert.equal(ui.elements.get('lightbox-img').src, 'https://cdn.example.com/fallback.jpg');
  assert.equal(ui.elements.get('lightbox-img').referrerPolicy, 'no-referrer');
  ui.elements.get('lightbox-download').click();
  const extAnchor = ui.createdElements.find(el => el.tagName === 'A' && el.href === 'https://cdn.example.com/fallback.jpg');
  assert.ok(extAnchor);
  assert.equal(extAnchor.referrerPolicy, 'no-referrer');
  assert.equal(extAnchor.clickCount, 1);
  ui.closeLightbox();
  ui.handleReset();
});
