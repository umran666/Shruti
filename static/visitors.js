// One random ID per page load makes retries idempotent; no chat data is sent.
(() => {
  const visitId = crypto.randomUUID();
  let registered = false;
  let busy = false;
  let attempts = 0;
  function show(label, data) {
    if (!Number.isSafeInteger(data.visitors) || data.visitors < 0) throw new Error('Invalid count');
    label.textContent = new Intl.NumberFormat().format(data.visitors);
  }
  async function refresh() {
    if (busy || document.visibilityState === 'hidden') return;
    busy = true;
    const label = document.getElementById('visitor-count');
    if (!registered) attempts += 1;
    try {
      if (!registered) {
        try {
          const saved = await fetch('/api/visitors', { cache: 'no-store', signal: AbortSignal.timeout(10000) });
          if (saved.ok) show(label, await saved.json());
        } catch { /* Registration can still succeed if the initial read failed. */ }
      }
      const response = await fetch('/api/visitors', {
        method: registered ? 'GET' : 'POST', cache: 'no-store',
        headers: registered ? {} : { 'Content-Type': 'application/json' },
        body: registered ? undefined : JSON.stringify({ visit_id: visitId }),
        signal: AbortSignal.timeout(45000)
      });
      if (!response.ok) throw new Error('Counter unavailable');
      const data = await response.json();
      registered = true;
      show(label, data);
    } catch {
      // A failed counter must never prevent chatting or display a made-up zero.
      if (!/^[0-9,]+$/.test(label.textContent)) label.textContent = '—';
    } finally {
      busy = false;
      if (!registered && attempts < 3) setTimeout(() => void refresh(), 2000);
    }
  }
  document.addEventListener('DOMContentLoaded', () => {
    void refresh();
    setInterval(() => void refresh(), 60000);
    document.addEventListener('visibilitychange', () => void refresh());
  });
})();
