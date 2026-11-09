// Transport fixtures exercise the real frontend lifecycle without a model download.
// Product code never returns these test responses.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const source = readFileSync(new URL('../static/app.js', import.meta.url), 'utf8');

class Element {
  constructor() {
    this.children = [];
    this.style = {};
    this.dataset = {};
    this.value = '';
    this.textContent = '';
    this.listeners = new Map();
    this.classList = { add() {}, remove() {} };
  }
  addEventListener(type, listener) {
    const listeners = this.listeners.get(type) || [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }
  setAttribute() {}
  appendChild(child) { this.children.push(child); child.parent = this; }
  replaceChildren() { this.children.forEach(child => { child.parent = null; }); this.children = []; }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter(child => child !== this);
    this.parent = null;
  }
  focus() {}
  scrollTo() {}
  animate() { return { cancel() {} }; }
}

function setup(client) {
  const elements = new Map();
  const timers = new Map();
  let timerId = 0;
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    },
    createElement() { return new Element(); },
    querySelectorAll() { return []; },
    addEventListener() {}
  };
  const context = vm.createContext({
    document, console, location: { origin: 'http://localhost:7860' },
    localStorage: { removeItem() {} },
    setTimeout(callback) { const id = ++timerId; timers.set(id, callback); return id; },
    clearTimeout(id) { timers.delete(id); },
    requestAnimationFrame(callback) { callback(); },
    stopAmbientParticles() {}, startAmbientParticles() {}, cancelWelcomeEffects() {},
    welcomeHeartBurst() {}, revealMessage() {}, heartBurst() {}, attachInputGlow() {}, addShimmer() {},
    fixtureClient: client
  });
  vm.runInContext(`${source}
    connectModel = async () => fixtureClient;
    globalThis.frontend = { state, sendMessage, stopGeneration, handleReset, handleNameSubmit, init };`, context);
  const frontend = context.frontend;
  frontend.init();
  frontend.state.currentScreen = 'chat';
  frontend.state.userName = 'Maya';
  return { ...frontend, elements, timers, context, history: () => JSON.parse(JSON.stringify(frontend.state.history)) };
}

function jobFixture() {
  const events = [];
  let resolveNext;
  let ended = false;
  const job = {
    cancelCalls: 0,
    async cancel() { this.cancelCalls += 1; },
    [Symbol.asyncIterator]() { return this; },
    next() {
      if (events.length) return Promise.resolve({ value: events.shift(), done: false });
      if (ended) return Promise.resolve({ done: true });
      return new Promise(resolve => { resolveNext = resolve; });
    },
    push(event) {
      if (resolveNext) { const resolve = resolveNext; resolveNext = null; resolve({ value: event, done: false }); }
      else events.push(event);
    },
    finish() {
      ended = true;
      if (resolveNext) { resolveNext({ done: true }); resolveNext = null; }
    }
  };
  return job;
}

async function eventually(predicate) {
  for (let attempt = 0; attempt < 20; attempt++) {
    if (predicate()) return;
    await new Promise(resolve => setImmediate(resolve));
  }
  assert.ok(predicate(), 'frontend did not reach the expected state');
}

function transport(...jobs) {
  return {
    calls: [],
    submit(endpoint, payload) {
      this.calls.push({ endpoint, payload: JSON.parse(JSON.stringify(payload)) });
      return jobs.shift();
    },
    close() {}
  };
}

test('stream replaces full reply, escapes text, and sends only prior complete pairs', async () => {
  const first = jobFixture();
  const second = jobFixture();
  const client = transport(first, second);
  const ui = setup(client);
  const pending = ui.sendMessage('<script>hello</script>');
  await eventually(() => client.calls.length === 1);
  assert.deepEqual(client.calls[0], {
    endpoint: '/chat', payload: { message: '<script>hello</script>', user_name: 'Maya', history: [] }
  });
  first.push({ type: 'status', stage: 'pending', position: 2 });
  await eventually(() => ui.elements.get('model-status').dataset.state === 'queued');
  first.push({ type: 'data', data: ['Hi'] });
  first.push({ type: 'data', data: ['Hi <b>Maya</b>'] });
  first.finish();
  await pending;
  assert.deepEqual(ui.history(), [
    { role: 'user', content: '<script>hello</script>' },
    { role: 'assistant', content: 'Hi <b>Maya</b>' }
  ]);
  const bubbles = ui.elements.get('chat-messages').children.map(wrapper => wrapper.children.at(-1));
  assert.equal(bubbles[0].textContent, '<script>hello</script>');
  assert.equal(bubbles[1].textContent, 'Hi <b>Maya</b>');
  assert.equal(bubbles[1].children.length, 0);
  const next = ui.sendMessage('Remember that?');
  await eventually(() => client.calls.length === 2);
  assert.deepEqual(client.calls[1].payload.history, ui.history());
  second.push({ type: 'data', data: ['Yes.'] }); second.finish();
  await next;
});

test('Stop cancels and retains a nonempty partial pair; late updates are ignored', async () => {
  const job = jobFixture();
  const ui = setup(transport(job));
  const pending = ui.sendMessage('Hello');
  await eventually(() => ui.state.active?.job === job);
  job.push({ type: 'data', data: ['Partial reply'] });
  await eventually(() => ui.state.active?.reply === 'Partial reply');
  ui.stopGeneration();
  await eventually(() => job.cancelCalls === 1);
  assert.deepEqual(ui.history(), [{ role: 'user', content: 'Hello' }, { role: 'assistant', content: 'Partial reply' }]);
  job.push({ type: 'data', data: ['Late reply must not be used'] }); job.finish();
  await pending;
  assert.equal(ui.history()[1].content, 'Partial reply');
  assert.equal(ui.elements.get('chat-messages').children.at(-1).dataset.stopped, 'true');
});

test('Stop before first output drops pair and cancels a submission that resolves later', async () => {
  const job = jobFixture();
  let resolveSubmission;
  const client = { submit: () => new Promise(resolve => { resolveSubmission = resolve; }), close() {} };
  const ui = setup(client);
  const pending = ui.sendMessage('Hello');
  await eventually(() => resolveSubmission);
  ui.stopGeneration();
  assert.deepEqual(ui.history(), []);
  assert.equal(ui.elements.get('chat-messages').children.length, 0);
  resolveSubmission(job);
  await pending;
  assert.equal(job.cancelCalls, 1);
});

test('failed partial turns disappear and a new send can retry', async () => {
  const failed = jobFixture(); const retry = jobFixture();
  const client = transport(failed, retry); const ui = setup(client);
  const pending = ui.sendMessage('Try this');
  await eventually(() => ui.state.active?.job === failed);
  failed.push({ type: 'data', data: ['Discard me'] });
  failed.push({ type: 'status', stage: 'error', message: 'Temporarily unavailable' });
  await pending;
  assert.deepEqual(ui.history(), []);
  assert.equal(ui.elements.get('chat-messages').children.length, 0);
  assert.equal(ui.elements.get('model-status').dataset.state, 'error');
  const retried = ui.sendMessage('Try this');
  await eventually(() => client.calls.length === 2);
  retry.push({ type: 'data', data: ['Success'] }); retry.finish();
  await retried;
  assert.equal(ui.history()[1].content, 'Success');
});

test('New Chat clears name/history and rejects stale stream events', async () => {
  const job = jobFixture(); const ui = setup(transport(job));
  const pending = ui.sendMessage('Old session');
  await eventually(() => ui.state.active?.job === job);
  ui.handleReset();
  await eventually(() => job.cancelCalls === 1);
  assert.equal(ui.state.userName, '');
  assert.equal(ui.state.currentScreen, 'welcome');
  job.push({ type: 'data', data: ['Old data'] }); job.finish();
  await pending;
  assert.deepEqual(ui.history(), []);
  assert.equal(ui.elements.get('chat-messages').children.length, 0);
});

test('welcome submits only once and reset cancels pending welcome timers', () => {
  const ui = setup(transport());
  ui.state.currentScreen = 'welcome';
  ui.elements.get('name-input').value = 'Maya';
  const event = { preventDefault() {} };
  ui.handleNameSubmit(event); ui.handleNameSubmit(event);
  assert.equal(ui.timers.size, 1);
  assert.equal(ui.elements.get('name-form').listeners.get('submit').length, 1);
  assert.equal(ui.elements.get('name-btn').listeners.has('click'), false);
  assert.equal(ui.elements.get('name-input').listeners.has('keydown'), false);
  ui.handleReset();
  assert.equal(ui.timers.size, 0);
  assert.equal(ui.elements.get('name-input').value, '');
});

test('empty model output is an error and never becomes assistant history', async () => {
  const job = jobFixture(); const ui = setup(transport(job));
  const pending = ui.sendMessage('Hello');
  await eventually(() => ui.state.active?.job === job);
  job.push({ type: 'data', data: [''] }); job.finish();
  await pending;
  assert.deepEqual(ui.history(), []);
  assert.equal(ui.elements.get('chat-messages').children.length, 0);
  assert.equal(ui.elements.get('model-status').dataset.state, 'error');
});

test('history retains the latest 50 complete pairs after completed and stopped turns', async () => {
  const completed = jobFixture(); const stopped = jobFixture();
  const client = transport(completed, stopped); const ui = setup(client);
  for (let i = 0; i < 50; i++) {
    ui.state.history.push({ role: 'user', content: `Question ${i}` }, { role: 'assistant', content: `Reply ${i}` });
  }
  const pending = ui.sendMessage('Question 50');
  await eventually(() => ui.state.active?.job === completed);
  assert.equal(client.calls[0].payload.history.length, 100);
  completed.push({ type: 'data', data: ['Reply 50'] }); completed.finish();
  await pending;
  assert.equal(ui.history().length, 100);
  assert.deepEqual(ui.history().slice(0, 2), [
    { role: 'user', content: 'Question 1' }, { role: 'assistant', content: 'Reply 1' }
  ]);
  const next = ui.sendMessage('Question 51');
  await eventually(() => ui.state.active?.job === stopped);
  assert.equal(client.calls[1].payload.history.length, 100);
  stopped.push({ type: 'data', data: ['Partial reply 51'] });
  await eventually(() => ui.state.active?.reply === 'Partial reply 51');
  ui.stopGeneration();
  stopped.finish();
  await next;
  const history = ui.history();
  assert.equal(history.length, 100);
  assert.equal(history[0].content, 'Question 2');
  assert.deepEqual(history.slice(-2), [
    { role: 'user', content: 'Question 51' }, { role: 'assistant', content: 'Partial reply 51' }
  ]);
  assert.ok(history.every((entry, index) => entry.role === (index % 2 ? 'assistant' : 'user')));
});

test('Stop settles the native-style local iterator before awaiting registration and cancel', async () => {
  const job = jobFixture();
  let registered;
  let confirmCancellation;
  job.return = async () => { job.finish(); return { done: true }; };
  job.wait_for_id = () => new Promise(resolve => { registered = resolve; });
  job.cancel = () => {
    job.cancelCalls += 1;
    return new Promise(resolve => { confirmCancellation = resolve; });
  };
  const ui = setup(transport(job));
  const pending = ui.sendMessage('Hello');
  await eventually(() => ui.state.active?.job === job);
  ui.stopGeneration();
  await pending;
  assert.equal(ui.state.active, null);
  assert.equal(ui.elements.get('stop-btn').hidden, true);
  assert.equal(job.cancelCalls, 0);
  await eventually(() => registered);
  registered('registered-event-id');
  await eventually(() => job.cancelCalls === 1);
  assert.deepEqual(ui.history(), []);
  confirmCancellation();
});

function deferred() {
  let resolve; let reject;
  const promise = new Promise((ok, fail) => { resolve = ok; reject = fail; });
  return { promise, resolve, reject };
}

for (const moment of ['registered job pending join', 'promised submit', 'Stop pending cancellation']) {
  test(`New Chat defers connection close until cancellation acknowledgement: ${moment}`, async () => {
    const registration = deferred(); const acknowledgement = deferred(); const submission = deferred();
    let queueJoined = false; let cancelled = false; let closeCalls = 0;
    const job = jobFixture();
    job.return = async () => { job.finish(); return { done: true }; };
    job.wait_for_id = () => registration.promise;
    job.cancel = async () => { job.cancelCalls += 1; await acknowledgement.promise; cancelled = true; };
    const client = {
      submitted: false,
      submit() { this.submitted = true; return moment === 'promised submit' ? submission.promise : job; },
      close() {
        closeCalls += 1;
        if (!queueJoined) registration.reject(new Error('queue/join aborted by client.close()'));
        assert.equal(cancelled, true, 'connection closed before cancellation acknowledgement');
      }
    };
    const ui = setup(client);
    ui.state.connection = Promise.resolve(client);
    const pending = ui.sendMessage('Queued request');
    await eventually(() => client.submitted);
    if (moment !== 'promised submit') await eventually(() => ui.state.active?.job === job);
    if (moment === 'Stop pending cancellation') ui.stopGeneration();
    ui.handleReset();
    assert.equal(ui.state.currentScreen, 'welcome');
    assert.equal(ui.state.active, null);
    assert.equal(closeCalls, 0);
    if (moment === 'promised submit') submission.resolve(job);
    await eventually(() => ui.state.cancellations.size === 1);
    assert.equal(closeCalls, 0);
    queueJoined = true; registration.resolve('event-id');
    await eventually(() => job.cancelCalls === 1);
    assert.equal(closeCalls, 0);
    acknowledgement.resolve();
    await pending;
    await eventually(() => closeCalls === 1);
    assert.equal(job.cancelCalls, 1);
    assert.deepEqual(ui.history(), []);
  });
}

test('reset during connection waits for stale connect to settle and never submits', async () => {
  const connection = deferred();
  let closeCalls = 0; let submitCalls = 0;
  const client = { close() { closeCalls += 1; }, submit() { submitCalls += 1; } };
  const ui = setup(client);
  ui.context.fixtureConnection = connection.promise;
  vm.runInContext('connectModel = () => fixtureConnection;', ui.context);
  ui.state.connection = connection.promise;
  const pending = ui.sendMessage('Do not submit');
  ui.handleReset();
  assert.equal(closeCalls, 0);
  connection.resolve(client);
  await pending;
  await eventually(() => closeCalls === 1);
  assert.equal(submitCalls, 0);
  assert.equal(ui.state.cancellations.size, 0);
});

test('reset during promised submission also releases the old client if submission rejects', async () => {
  const submission = deferred(); let closeCalls = 0; let submitted = false;
  const client = {
    close() { closeCalls += 1; },
    submit() { submitted = true; return submission.promise; }
  };
  const ui = setup(client); ui.state.connection = Promise.resolve(client);
  const pending = ui.sendMessage('Cannot submit');
  await eventually(() => submitted);
  ui.handleReset();
  assert.equal(closeCalls, 0);
  submission.reject(new Error('Submission failed'));
  await pending;
  await eventually(() => closeCalls === 1);
  assert.equal(ui.state.currentScreen, 'welcome');
  assert.equal(ui.elements.get('model-status').dataset.state, 'ready');
  assert.equal(ui.state.cancellations.size, 0);
});
