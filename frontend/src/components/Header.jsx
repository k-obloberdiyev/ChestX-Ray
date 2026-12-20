import React from 'react';
import { translations } from '../i18n';

const LANGUAGES = [['uz', 'UZ', '🇺🇿'], ['ru', 'RU', '🇷🇺'], ['en', 'EN', '🇬🇧']];

export function LangSwitch({ lang, setLang }) {
  return (
    <div role="group" aria-label={translations[lang].lang_label} className="flex items-center bg-surface-container-low p-1 rounded-full border border-outline-variant/40 shadow-xs">
      {LANGUAGES.map(([code, label, flag]) => (
        <button
          key={code}
          type="button"
          onClick={() => setLang(code)}
          aria-pressed={lang === code}
          className={`px-2 sm:px-3 py-1 rounded-full text-xs font-bold transition-all cursor-pointer ${
            lang === code
              ? 'bg-primary text-white shadow-sm'
              : 'text-on-surface-variant hover:text-on-surface'
          }`}
        >
          {label} <span aria-hidden="true" className="hidden sm:inline">{flag}</span>
        </button>
      ))}
    </div>
  );
}

export default function Header({ onNewAnalysis, onOpenMenu, lang = 'uz', setLang, currentUser, onChangePassword, onLogout }) {
  const t = translations[lang] || translations.uz;

  return (
    <header className="fixed top-0 left-0 lg:left-[280px] right-0 h-20 bg-surface/80 backdrop-blur-xl z-40 px-4 sm:px-6 flex items-center justify-between gap-2 border-b border-surface-container-high">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMenu}
          aria-label={t.menu_open}
          className="lg:hidden w-10 h-10 shrink-0 rounded-full hover:bg-surface-container-high flex items-center justify-center text-on-surface cursor-pointer"
        >
          <span aria-hidden="true" className="material-symbols-outlined">menu</span>
        </button>
        {/* Wrapped: the icon font's own CSS sets display, which would undo `hidden` */}
        <span aria-hidden="true" className="hidden xl:flex">
          <span className="material-symbols-outlined text-primary text-[26px] font-light">local_hospital</span>
        </span>
        <div className="hidden md:flex flex-col min-w-0">
          <span className="font-geist text-base font-bold text-on-surface truncate">{t.dash_title}</span>
          <span className="text-[11px] text-on-surface-variant font-medium truncate">{t.system_status}</span>
        </div>
      </div>

      <div className="flex items-center gap-2 sm:gap-4 shrink-0">
        {/* Language Selector */}
        <LangSwitch lang={lang} setLang={setLang} />

        <button
          onClick={onNewAnalysis}
          aria-label={t.nav_new_analysis}
          className="px-3 sm:px-5 py-2.5 bg-primary text-white rounded-full text-xs font-semibold flex items-center gap-2 hover:bg-primary-container transition-all shadow-md cursor-pointer"
        >
          <span aria-hidden="true" className="material-symbols-outlined text-[18px]">upload_file</span>
          <span className="hidden sm:inline">{t.nav_new_analysis}</span>
        </button>

        {/* User info + logout */}
        {currentUser && (
          <div className="flex items-center gap-2 sm:pl-2 sm:border-l border-outline-variant/30">
            <div aria-hidden="true" className="w-8 h-8 rounded-full bg-primary/15 hidden xl:flex items-center justify-center text-primary font-bold text-sm">
              {(currentUser.username || 'D').charAt(0).toUpperCase()}
            </div>
            <div className="hidden xl:flex flex-col">
              <span className="text-xs font-bold text-on-surface leading-tight">{currentUser.username}</span>
              <span className="text-[10px] text-on-surface-variant leading-tight">{currentUser.role}</span>
            </div>
            <button
              onClick={onChangePassword}
              title={t.pw_title}
              aria-label={t.pw_title}
              className="w-8 h-8 rounded-full hover:bg-surface-container-high flex items-center justify-center text-on-surface-variant hover:text-primary transition cursor-pointer"
            >
              <span aria-hidden="true" className="material-symbols-outlined text-[18px]">key</span>
            </button>
            <button
              onClick={onLogout}
              title={t.btn_logout}
              aria-label={t.btn_logout}
              className="w-8 h-8 rounded-full hover:bg-surface-container-high flex items-center justify-center text-on-surface-variant hover:text-error transition cursor-pointer"
            >
              <span aria-hidden="true" className="material-symbols-outlined text-[18px]">logout</span>
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
