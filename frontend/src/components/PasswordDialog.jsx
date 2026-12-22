import React, { useEffect, useState } from 'react';
import { translations } from '../i18n';
import { apiFetch, errorText } from '../api';

const FIELDS = [
  ['current', 'pw_current', 'current-password'],
  ['next', 'pw_new', 'new-password'],
  ['repeat', 'pw_repeat', 'new-password'],
];

export default function PasswordDialog({ onClose, onChanged, lang }) {
  const t = translations[lang];
  const [form, setForm] = useState({ current: '', next: '', repeat: '' });
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const [done, setDone] = useState(false);

  // On the window: after "Save" the button is switched off for a moment and the dialog loses the focus
  useEffect(() => {
    const onKey = (e) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!form.current) return setError(t.pw_need_current);
    if (form.next.trim().length < 8) return setError(t.pw_short);
    if (form.next !== form.repeat) return setError(t.pw_mismatch);
    setError('');
    setSaving(true);
    try {
      const res = await apiFetch('/api/auth/password', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ current_password: form.current, new_password: form.next }),
      });
      if (res.ok) {
        setDone(true);
        onChanged();
      } else {
        setError(await errorText(res, t));
      }
    } catch {
      setError(t.err_network);
    }
    setSaving(false);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="password-title"
      className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
    >
      <div className="bg-surface-container-lowest rounded-3xl max-w-md w-full max-h-full overflow-y-auto p-6 border border-outline-variant/30 shadow-2xl">
        <div className="flex items-center justify-between pb-3 border-b border-outline-variant/30 mb-4">
          <h3 id="password-title" className="font-geist text-lg font-bold text-primary flex items-center gap-2">
            <span aria-hidden="true" className="material-symbols-outlined">key</span>
            {t.pw_title}
          </h3>
          <button
            type="button"
            aria-label={t.pt_close}
            onClick={onClose}
            className="p-1.5 hover:bg-surface-container-high rounded-full transition-colors cursor-pointer"
          >
            <span aria-hidden="true" className="material-symbols-outlined text-lg">close</span>
          </button>
        </div>

        {done ? (
          <div className="space-y-4">
            <p role="status" className="text-sm text-on-surface">{t.pw_done}</p>
            <div className="flex justify-end">
              <button type="button" autoFocus onClick={onClose} className="px-5 py-2 bg-primary text-white rounded-xl text-xs font-bold hover:bg-primary-container shadow-md cursor-pointer">
                {t.pt_close}
              </button>
            </div>
          </div>
        ) : (
          <form onSubmit={handleSubmit} noValidate className="space-y-4 text-xs">
            {FIELDS.map(([name, label, autoComplete], i) => (
              <div key={name}>
                <label htmlFor={`pw-${name}`} className="block font-bold text-on-surface mb-1">{t[label]}</label>
                <input
                  id={`pw-${name}`}
                  type="password"
                  autoFocus={i === 0}
                  autoComplete={autoComplete}
                  value={form[name]}
                  onChange={(e) => setForm({ ...form, [name]: e.target.value })}
                  className="w-full p-2.5 bg-surface-container-low border border-outline-variant/50 rounded-xl text-sm focus:outline-none focus:border-primary text-on-surface"
                />
              </div>
            ))}
            <p className="text-on-surface-variant">{t.pw_hint}</p>
            {error && <p role="alert" className="text-error font-semibold">{error}</p>}
            <div className="pt-3 border-t border-outline-variant/30 flex items-center justify-end gap-2">
              <button type="button" onClick={onClose} className="px-4 py-2 bg-surface-container-high text-on-surface rounded-xl text-xs font-bold hover:bg-surface-container-highest cursor-pointer">
                {t.btn_cancel}
              </button>
              <button type="submit" disabled={saving} className="px-5 py-2 bg-primary text-white rounded-xl text-xs font-bold hover:bg-primary-container shadow-md disabled:opacity-60 cursor-pointer">
                {t.pw_save}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
