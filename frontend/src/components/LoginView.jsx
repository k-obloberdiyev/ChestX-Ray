import React, { useState } from 'react';
import { translations } from '../i18n';
import { errorText, setToken } from '../api';
import { LangSwitch } from './Header';

export default function LoginView({ onLoginSuccess, lang, setLang, expired }) {
  const t = translations[lang];
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [showPass, setShowPass] = useState(false);

  const handleLogin = async (e) => {
    e.preventDefault();
    if (!email.trim() || !password) return setError(t.login_empty);
    setError('');
    setLoading(true);
    try {
      const res = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: email.trim().toLowerCase(), password })
      });
      if (res.ok) {
        const user = await res.json();
        setToken(user.token);
        onLoginSuccess(user);
      } else {
        setError(res.status === 401 ? t.login_wrong : await errorText(res, t));
      }
    } catch {
      setError(t.err_network);
    }
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-[#0f172a] via-[#1e3a8a] to-[#0f2357] flex items-center justify-center p-4 relative overflow-hidden">
      {/* Background blobs */}
      <div className="absolute top-0 left-0 w-[500px] h-[500px] bg-blue-600/20 rounded-full blur-3xl -translate-x-1/2 -translate-y-1/2 pointer-events-none" />
      <div className="absolute bottom-0 right-0 w-[400px] h-[400px] bg-teal-500/15 rounded-full blur-3xl translate-x-1/4 translate-y-1/4 pointer-events-none" />

      <div className="w-full max-w-md relative z-10">
        <div className="flex justify-center mb-6">
          <LangSwitch lang={lang} setLang={(l) => { setLang(l); setError(''); }} />
        </div>

        {/* Brand */}
        <div className="text-center mb-8">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-3xl bg-white/10 backdrop-blur-sm border border-white/20 mb-4 shadow-xl">
            <span aria-hidden="true" className="material-symbols-outlined text-white text-[36px]">radiology</span>
          </div>
          <h1 className="text-3xl font-bold text-white font-geist tracking-tight">
            AvicennaX <span className="text-teal-300">AI</span>
          </h1>
          <p className="text-sm text-blue-200 mt-1">{t.login_tagline}</p>
        </div>

        {/* Login Card */}
        <div className="bg-white/10 backdrop-blur-xl border border-white/20 rounded-3xl p-8 shadow-2xl">
          <div className="mb-6">
            <h2 className="text-lg font-bold text-white font-geist">{t.login_title}</h2>
            <p className="text-xs text-blue-200/80 mt-1">
              {t.login_hint}
            </p>
          </div>

          <form onSubmit={handleLogin} noValidate className="flex flex-col gap-4">
            {/* Email */}
            <div className="flex flex-col gap-1.5">
              <label htmlFor="login-email" className="text-xs font-bold text-white/60 uppercase tracking-wider">{t.login_email}</label>
              <input
                id="login-email"
                type="email"
                autoComplete="username"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="doctor@clinic.uz"
                className="w-full bg-white/10 border border-white/20 rounded-2xl px-4 py-3 text-sm text-white placeholder-white/30 focus:outline-none focus:ring-2 focus:ring-teal-400/60 transition"
              />
            </div>

            {/* Password */}
            <div className="flex flex-col gap-1.5">
              <label htmlFor="login-password" className="text-xs font-bold text-white/60 uppercase tracking-wider">{t.login_password}</label>
              <div className="relative">
                <input
                  id="login-password"
                  type={showPass ? 'text' : 'password'}
                  autoComplete="current-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full bg-white/10 border border-white/20 rounded-2xl px-4 py-3 text-sm text-white placeholder-white/30 focus:outline-none focus:ring-2 focus:ring-teal-400/60 transition pr-12"
                />
                <button
                  type="button"
                  onClick={() => setShowPass((v) => !v)}
                  aria-label={showPass ? t.login_hide : t.login_show}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-white/40 hover:text-white transition cursor-pointer"
                >
                  <span aria-hidden="true" className="material-symbols-outlined text-[18px]">
                    {showPass ? 'visibility_off' : 'visibility'}
                  </span>
                </button>
              </div>
            </div>

            {/* Error */}
            {(error || expired) && (
              <div role="alert" className="bg-red-500/20 border border-red-400/30 text-red-200 text-xs font-medium px-4 py-2.5 rounded-xl flex items-center gap-2">
                <span aria-hidden="true" className="material-symbols-outlined text-[16px]">error</span>
                {error || t.login_expired}
              </div>
            )}

            {/* Submit */}
            <button
              type="submit"
              disabled={loading}
              className="w-full py-3.5 rounded-2xl bg-teal-400 hover:bg-teal-300 text-[#0f172a] text-sm font-bold transition-all shadow-lg disabled:opacity-60 flex items-center justify-center gap-2 cursor-pointer mt-1"
            >
              {loading && (
                <span className="w-4 h-4 border-2 border-[#0f172a]/30 border-t-[#0f172a] rounded-full animate-spin" />
              )}
              {t.login_submit}
            </button>
          </form>
        </div>

        {/* Footer note */}
        <p className="text-center text-white/30 text-xs mt-6">
          {t.login_help}
        </p>
        <p className="text-center text-white/40 text-[10px] mt-1">
          {t.footer_note}
        </p>
      </div>
    </div>
  );
}
