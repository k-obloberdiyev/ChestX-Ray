import { translations } from './i18n';

// Authenticated API access. The login token lives in sessionStorage (cleared when the tab closes).
const TOKEN_KEY = 'avicenna_token';

export const getToken = () => sessionStorage.getItem(TOKEN_KEY);
export const setToken = (token) => sessionStorage.setItem(TOKEN_KEY, token);
export const clearToken = () => {
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(REMOTE_KEY); // the next doctor has to agree for themselves
  sessionStorage.removeItem(STUDY_REMOTE_KEY);
};

// Did the doctor agree, in this session, that X-rays may go to the remote GPU?
const REMOTE_KEY = 'avicenna_remote_ok';
export const remoteAccepted = () => sessionStorage.getItem(REMOTE_KEY) === '1';
export const acceptRemote = () => sessionStorage.setItem(REMOTE_KEY, '1');
// CT/MRI slices are asked about separately: agreeing for one X-ray does not cover a whole study.
const STUDY_REMOTE_KEY = 'avicenna_study_remote_ok';
export const studyRemoteAccepted = () => sessionStorage.getItem(STUDY_REMOTE_KEY) === '1';
export const acceptStudyRemote = () => sessionStorage.setItem(STUDY_REMOTE_KEY, '1');

// The token goes in two headers: Colab's proxy drops Authorization.
const authHeaders = (token) => (token ? { Authorization: `Bearer ${token}`, 'X-Avicenna-Token': token } : {});

// fetch() with the login headers. A 401 means the session ended: clear it and tell App to log out.
export async function apiFetch(url, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}), ...authHeaders(token) };
  const res = await fetch(url, { ...options, headers });
  // Compare tokens: a slow request from the previous session must not end the new one
  if (res.status === 401 && token && token === getToken()) {
    clearToken();
    window.dispatchEvent(new Event('avicenna:logout'));
  }
  return res;
}

// The server words its errors in Uzbek (a few in English): translate the ones a doctor can meet.
const SERVER_ERRORS = [
  ["Juda ko'p noto'g'ri urinish", 'err_too_many'],
  ["Joriy parol noto'g'ri", 'pw_wrong'],
  ['Yangi parol kamida', 'pw_short'],
  ['Yangi parol eskisidan', 'pw_same'],
  ['Rasm rangli', 'err_not_xray'],
  ['Bu DICOM fayl rentgen emas', 'err_not_xray_dicom'],
  ['DICOM faylda', 'err_dicom_frames'],
  ['Rasm juda kichik', 'err_image_small'],
  ['Rasm deyarli', 'err_blank_image'],
  ["Qo'llab-quvvatlanmaydigan fayl", 'err_file_type'],
  ["Fayl hajmi juda katta: bitta tekshiruv", 'vol_err_too_large'],
  ['Fayl hajmi', 'err_file_size'],
  ['File size', 'err_file_size'],
  ["Yuklangan fayl bo'sh", 'err_file_empty'],
  ['Uploaded file is corrupted', 'err_file_bad'],
  ["PDF faylini o'qishda", 'err_file_bad'],
  // CT/MRI loader refusals (src/cxr/volume/load.py: each message starts with a fixed phrase) and the study
  // upload's own Uzbek ones, so uz/ru/en users read them in their language. A translation that is a function
  // gets the numbers of the message (e.g. how many slices, and the limit).
  ['Too few slices', 'vol_err_few_slices'],
  ['Too many slices', 'vol_err_many_slices'],
  ['Not a CT or MR image', 'vol_err_modality'],
  ['Multi-frame', 'vol_err_multiframe'],
  ['Colour DICOM', 'vol_err_colour'],
  ['Deflated DICOM', 'vol_err_deflated'],
  ['Only axial series', 'vol_err_axial'],
  ['The study is too large', 'vol_err_too_large'],
  ['Too many files', 'vol_err_files'],
  ["Fayllar soni juda ko'p", 'vol_err_files'],
  ['The zip file is damaged', 'vol_err_zip'],
  ['A NIfTI file is damaged', 'vol_err_nifti'],
  ['Only 3D NIfTI', 'vol_err_nifti_4d'],
  ['No CT or MR series', 'vol_err_no_series'],
  ['A series has slices of different sizes', 'vol_err_sizes'],
  ['A series has several slices at the same position', 'vol_err_positions'],
  ['The pixel data cannot be decoded', 'vol_err_decode'],
  ['Yuklash uzildi', 'vol_err_cut'],
  ["Yuklash to'liq emas", 'vol_err_cut'],
  ["CT/MRT bo'limi yoqilmagan", 'vol_err_off'],
];

// What to show for a failed response. The server's own failures (5xx) have no useful text.
export async function errorText(res, t) {
  const { detail } = await res.json().catch(() => ({}));
  if (typeof detail !== 'string' || res.status >= 500) return t.err_server;
  const known = SERVER_ERRORS.find(([start]) => detail.startsWith(start));
  const text = known && t[known[1]];
  if (typeof text === 'function') return text(...(detail.match(/\d+/g) || []).map(Number));
  return text || detail;
}

// The printable report needs the auth header, so fetch it and open it from a blob URL.
export async function openReport(patientId, scanId) {
  const win = window.open('', '_blank'); // open now, while still inside the click, so popup blockers allow it
  const res = await apiFetch(`/api/pdf/${encodeURIComponent(patientId)}?scan_id=${encodeURIComponent(scanId)}`).catch(() => null);
  if (!res?.ok) {
    win?.close();
    alert((translations[document.documentElement.lang] || translations.uz).err_report);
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

// POST a FormData with upload progress (fetch() cannot report it, so this uses XMLHttpRequest).
// onProgress gets a share from 0 to 1 while the bytes go up. Resolves to a Response, like apiFetch, so
// errorText() works on it; rejects on a network failure, and with an AbortError when the signal aborts.
export function apiUpload(url, body, onProgress, signal) {
  return new Promise((resolve, reject) => {
    const token = getToken();
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    Object.entries(authHeaders(token)).forEach(([name, value]) => xhr.setRequestHeader(name, value));
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
    xhr.onload = () => {
      if (xhr.status === 401 && token && token === getToken()) {
        clearToken();
        window.dispatchEvent(new Event('avicenna:logout'));
      }
      const empty = [204, 205, 304].includes(xhr.status); // a Response with these may not have a body
      resolve(new Response(empty ? null : xhr.responseText, {
        status: xhr.status,
        headers: { 'Content-Type': xhr.getResponseHeader('Content-Type') || 'application/json' },
      }));
    };
    xhr.onerror = () => reject(new TypeError('Network error'));
    xhr.onabort = () => reject(new DOMException('Aborted', 'AbortError'));
    signal?.addEventListener('abort', () => xhr.abort());
    xhr.send(body);
  });
}
