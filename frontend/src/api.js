// Authenticated API access. The login token lives in sessionStorage (cleared when the tab closes).
const TOKEN_KEY = 'avicenna_token';

export const getToken = () => sessionStorage.getItem(TOKEN_KEY);
export const setToken = (token) => sessionStorage.setItem(TOKEN_KEY, token);
export const clearToken = () => sessionStorage.removeItem(TOKEN_KEY);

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
