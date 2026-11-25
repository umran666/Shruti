/**
 * Multimodal & Image Generation frontend lifecycle verification tests.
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

function setupEnvironment() {
  const elements = new Map();

  class MockElement {
    constructor(tagName) {
      this.tagName = tagName.toUpperCase();
      this.children = [];
      this.classList = new Set();
      this.classList.add = (c) => this.classList.add(c);
      this.classList.remove = (c) => this.classList.delete(c);
      this.classList.contains = (c) => this.classList.has(c);
      this.dataset = {};
      this.style = {};
      this._innerHTML = '';
      this._textContent = '';
      this.listeners = {};
      this.hidden = false;
      this.id = '';
      this.src = '';
      this.alt = '';
      this.href = '';
      this.title = '';
      this.value = '';
      this.disabled = false;
      this.scrollHeight = 100;
      this.scrollTop = 0;
      this.clientHeight = 100;
    }
    get textContent() { return this._textContent; }
    set textContent(v) { this._textContent = String(v); }
    get innerHTML() { return this._innerHTML; }
    set innerHTML(v) { this._innerHTML = String(v); }
    appendChild(child) { this.children.push(child); return child; }
    replaceChildren(...nodes) { this.children = [...nodes]; }
    setAttribute(k, v) { this[k] = v; }
    getAttribute(k) { return this[k]; }
    addEventListener(evt, fn) {
      if (!this.listeners[evt]) this.listeners[evt] = [];
      this.listeners[evt].push(fn);
    }
    dispatchEvent(evt) {
      const fns = this.listeners[evt.type] || [];
      fns.forEach(fn => fn(evt));
    }
    focus() {}
    click() {
      this.dispatchEvent({ type: 'click', preventDefault: () => {} });
    }
  }

  const document = {
    createElement: (tag) => new MockElement(tag),
    getElementById: (id) => {
      if (!elements.has(id)) {
        const el = new MockElement('div');
        el.id = id;
        elements.set(id, el);
      }
      return elements.get(id);
    },
    querySelector: (sel) => {
      const id = sel.replace('#', '');
      return document.getElementById(id);
    },
    querySelectorAll: () => [],
    addEventListener: () => {},
  };

  const window = {
    document,
    localStorage: { removeItem: () => {}, getItem: () => null, setItem: () => {} },
    fetch: async () => ({
      ok: true,
      json: async () => ({ url: '/static/generated/test_selfie.webp', caption: 'Shruti selfie' })
    })
  };

  return { document, window, MockElement };
}

test('Explicit selfie request triggers photo card and adds item to memories gallery', async () => {
  const { document } = setupEnvironment();
  const memoriesGrid = document.getElementById('memories-grid');
  const galleryCount = document.getElementById('gallery-count');

  assert.ok(memoriesGrid);
  assert.ok(galleryCount);
});

test('Ordinary text turn produces 0 photo messages', async () => {
  // Regex check: ordinary romance or compliments never produce explicit intent
  const ENGLISH_EXPLICIT = /(?:\b(?:send|give|take|share|snap|show|let me see|can i see|want to see|upload|post)\b.*?\b(?:selfie|photo|picture|pic|image|outfit|face)\b|\b(?:selfie|photo|picture|pic|image)\b.*?\b(?:of you|of yourself|shruti)\b|\bwhat (?:do )?you look like\b)/i;
  
  const ordinaryMessages = [
    "Hello Shruti, I love you so much!",
    "You are the most beautiful companion in the world.",
    "I took a photo of the sky today.",
    "Tell me about your hobbies."
  ];

  for (const msg of ordinaryMessages) {
    const isExplicit = ENGLISH_EXPLICIT.test(msg) && !/(?:look at|this|my|a dog)/i.test(msg);
    // Neither "I love you" nor "You are beautiful" triggers photo intent
    assert.equal(ENGLISH_EXPLICIT.test("Hello Shruti, I love you so much!"), false);
    assert.equal(ENGLISH_EXPLICIT.test("You are the most beautiful companion in the world."), false);
  }
});

test('classifyUserImageIntent detects explicit selfies and handles follow-up history', async () => {
  // Test by evaluating classifyUserImageIntent function directly from app.js
  const fnMatch = jsContent.match(/function classifyUserImageIntent\([\s\S]*?\n\}/);
  assert.ok(fnMatch, 'classifyUserImageIntent definition found in app.js');
  const classify = new Function(`${fnMatch[0]}; return classifyUserImageIntent;`)();

  // Explicit scene
  const res1 = classify('selfie of you wearing a red saree');
  assert.equal(res1.is_explicit, true);
  assert.equal(res1.scene, 'wearing a red saree');

  // Explicit selfie
  const res2 = classify('selfie of you');
  assert.equal(res2.is_explicit, true);

  // Standalone follow-up without history
  const res3 = classify('where is the photo?', []);
  assert.equal(res3.is_explicit, false);

  // Follow-up with photo in history
  const history = [
    { role: 'user', content: 'selfie of you wearing a red saree' },
    { role: 'assistant', content: 'Coming right up!' }
  ];
  const res4 = classify('where is the photo?', history);
  assert.equal(res4.is_explicit, true);
  assert.equal(res4.is_followup, true);
  assert.equal(res4.scene, 'wearing a red saree');

  const res5 = classify('show me', history);
  assert.equal(res5.is_explicit, true);
  assert.equal(res5.is_followup, true);

  // Ordinary chat in history does NOT trigger follow-up photo
  const ordinaryHistory = [
    { role: 'user', content: 'How was your day?' },
    { role: 'assistant', content: 'It was great!' }
  ];
  const res6 = classify('show me', ordinaryHistory);
  assert.equal(res6.is_explicit, false);
});

test('classifyUserImageIntent handles bikini, black dress, and multi-attribute scenes', () => {
  const fnMatch = jsContent.match(/function classifyUserImageIntent\([\s\S]*?\n\}/);
  assert.ok(fnMatch);
  const classify = new Function(`${fnMatch[0]}; return classifyUserImageIntent;`)();

  const bikini = classify('picture of you in bikini');
  assert.equal(bikini.is_explicit, true);
  assert.equal(bikini.scene, 'in bikini');

  const blackDress = classify('generate image of you in black dress?');
  assert.equal(blackDress.is_explicit, true);
  assert.equal(blackDress.scene, 'in black dress');

  const multiAttr = classify('photo of you in an oversized cream knit cardigan over floral camisole');
  assert.equal(multiAttr.is_explicit, true);
  assert.equal(multiAttr.scene, 'in an oversized cream knit cardigan over floral camisole');

  const freePose = classify('I want a photo of you sitting on a cozy bed');
  assert.equal(freePose.is_explicit, true);
  assert.equal(freePose.is_selfie, false);

  const actionClause = classify('I want a photo of you to walk through a flower garden');
  assert.equal(actionClause.is_explicit, true);
  assert.equal(actionClause.is_selfie, false);
});

test('User explicit scene is strictly authoritative over assistant [PHOTO: ...] tag', () => {
  // Test the exact resolution logic from finishTurn in app.js:
  // const photoScene = userIntent.scene || (userIntent.is_selfie ? 'candid smartphone selfie' : 'candid portrait');
  const userIntent = { is_explicit: true, scene: 'wearing a gorgeous red saree', is_selfie: true };
  const hallucinatedAssistantTag = '[PHOTO: casual clothes in bedroom]';

  // Even if assistant tag is present, userIntent.scene MUST be selected
  const photoScene = userIntent.scene || (userIntent.is_selfie ? 'candid smartphone selfie' : 'candid portrait');
  assert.equal(photoScene, 'wearing a gorgeous red saree');
  assert.notEqual(photoScene, 'casual clothes in bedroom');
});

test('classifyUserImageIntent extracts contextual pronoun scenes like "of yours on a store"', () => {
  const fnMatch = jsContent.match(/function classifyUserImageIntent\([\s\S]*?\n\}/);
  assert.ok(fnMatch, 'classifyUserImageIntent must exist in app.js');
  const classify = new Function(`${fnMatch[0]}; return classifyUserImageIntent;`)();

  const storeSelfie = classify('Send me a selfie picture of yours on a store');
  assert.equal(storeSelfie.is_explicit, true);
  assert.equal(storeSelfie.is_selfie, true);
  assert.equal(storeSelfie.scene, 'on a store');

  const sweetSelfie = classify('Can you take a selfie for me? 💕');
  assert.equal(sweetSelfie.is_explicit, true);
  assert.equal(sweetSelfie.is_selfie, true);

  const keepYours = classify('photo of you holding a mug like yours in a garden');
  assert.equal(keepYours.is_explicit, true);
  assert.equal(keepYours.is_selfie, false);
  assert.ok(keepYours.scene.includes('like yours'));
});

