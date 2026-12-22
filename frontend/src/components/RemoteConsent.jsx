import React from 'react';
import { translations } from '../i18n';
import { acceptRemote } from '../api';

// Shown before the first X-ray of a session goes to the remote GPU. The server enforces it too.
// The CT/MRI chat passes its own title, text and accept (slices of a whole study are a separate consent).
export default function RemoteConsent({ lang, onAccept, title, text, accept = acceptRemote }) {
  const t = translations[lang] || translations.uz;
  return (
    <div className="rounded-2xl bg-amber-50 border border-amber-300 text-amber-900 p-3 text-xs space-y-2">
      <p className="font-bold">{title || t.remote_title}</p>
      <p>{text || t.remote_text}</p>
      <button
        type="button"
        onClick={() => { accept(); onAccept(); }}
        className="px-3 py-1.5 rounded-full bg-amber-600 text-white font-semibold cursor-pointer"
      >
        {t.remote_accept}
      </button>
    </div>
  );
}
