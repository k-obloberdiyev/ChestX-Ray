// Authenticated API access. The login token lives in sessionStorage (cleared when the tab closes).
const TOKEN_KEY = 'avicenna_token';

export const getToken = () => sessionStorage.getItem(TOKEN_KEY);
export const setToken = (token) => sessionStorage.setItem(TOKEN_KEY, token);
export const clearToken = () => {
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(REMOTE_KEY); // the next doctor has to agree for themselves
};

// Did the doctor agree, in this session, that X-rays may go to the remote GPU?
const REMOTE_KEY = 'avicenna_remote_ok';
export const remoteAccepted = () => sessionStorage.getItem(REMOTE_KEY) === '1';
export const acceptRemote = () => sessionStorage.setItem(REMOTE_KEY, '1');

// fetch() with the Authorization header. A 401 means the session ended: clear it and tell App to log out.
export async function apiFetch(url, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(url, { ...options, headers });
  if (res.status === 401 && token) {
    clearToken();
    window.dispatchEvent(new Event('avicenna:logout'));
  }
  return res;
}

// The printable report needs the auth header, so fetch it and open it from a blob URL.
export async function openReport(patientId) {
  const win = window.open('', '_blank'); // open now, while still inside the click, so popup blockers allow it
  const res = await apiFetch(`/api/pdf/${encodeURIComponent(patientId)}`);
  if (!res.ok) {
    win?.close();
    alert("Hisobotni ochib bo'lmadi.");
    return;
  }
  const url = URL.createObjectURL(new Blob([await res.text()], { type: 'text/html' }));
  if (win) win.location.href = url;
  else window.location.href = url;
}

// POST, then call onEvent for each line of JSON as it arrives. Aborting the signal ends the request,
// and the server then stops the model.
export async function apiStream(url, body, onEvent, signal) {
  const res = await apiFetch(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
  });
  if (!res.ok) {
    const { detail } = await res.json().catch(() => ({}));
    throw new Error(typeof detail === 'string' ? detail : res.statusText);
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      const lines = (buffer + value).split('\n');
      buffer = lines.pop(); // the last piece may be half a line
      lines.filter(Boolean).forEach((line) => onEvent(JSON.parse(line)));
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}
