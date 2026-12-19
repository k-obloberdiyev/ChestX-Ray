import React, { useEffect } from 'react';
import { translations } from '../i18n';

export default function Sidebar({ activeTab, setActiveTab, open, onClose, lang = 'uz' }) {
  const t = translations[lang] || translations.uz;

  useEffect(() => {
    if (!open) return;
    const onKey = (e) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  // Always visible from 1024 px up; below that a drawer opened from the header
  return (
    <>
    {open && <div onClick={onClose} className="lg:hidden fixed inset-0 bg-black/50 z-50" />}
    <aside className={`fixed left-0 top-0 h-full w-[280px] bg-surface-container shadow-[2px_0_12px_rgba(0,0,0,0.02)] z-50 flex flex-col pt-6 pb-8 overflow-y-auto transition-all lg:visible lg:translate-x-0 ${open ? '' : 'invisible -translate-x-full'}`}>
      {/* Logo */}
      <div className="px-6 mb-10 flex flex-col gap-1">
        <div className="flex items-center gap-3">
          <img
            alt=""
            className="h-10 w-auto object-contain"
            src="/logo-icon.png"
          />
          <span className="font-geist text-xl lg:text-2xl font-bold text-primary tracking-tight whitespace-nowrap">AvicennaX AI</span>
          <button
            type="button"
            onClick={onClose}
            aria-label={t.menu_close}
            className="lg:hidden ml-auto w-8 h-8 shrink-0 rounded-full hover:bg-surface-container-high flex items-center justify-center text-on-surface-variant cursor-pointer"
          >
            <span aria-hidden="true" className="material-symbols-outlined text-[20px]">close</span>
          </button>
        </div>
      </div>

      {/* Links */}
      <nav className="flex-1 px-4 space-y-1">
        <button
          onClick={() => setActiveTab('asosiy')}
          aria-current={activeTab === 'asosiy' ? 'page' : undefined}
          className={`w-full flex items-center px-4 py-3 rounded-xl transition-all group font-semibold text-left ${
            activeTab === 'asosiy'
              ? 'bg-primary-container text-on-primary-container shadow-sm'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span aria-hidden="true" className="material-symbols-outlined mr-4 group-hover:scale-110 transition-transform">dashboard</span>
          <span className="font-geist text-sm uppercase font-semibold">{t.nav_dashboard}</span>
        </button>

        <button
          onClick={() => setActiveTab('qoralama')}
          aria-current={activeTab === 'qoralama' ? 'page' : undefined}
          className={`w-full flex items-center px-4 py-3 rounded-xl transition-all group font-semibold text-left ${
            activeTab === 'qoralama'
              ? 'bg-primary-container text-on-primary-container shadow-sm'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span aria-hidden="true" className="material-symbols-outlined mr-4 group-hover:scale-110 transition-transform">edit_note</span>
          <span className="font-geist text-sm uppercase font-semibold">{t.nav_draft}</span>
        </button>

        <button
          onClick={() => setActiveTab('bemorlar')}
          aria-current={activeTab === 'bemorlar' ? 'page' : undefined}
          className={`w-full flex items-center px-4 py-3 rounded-xl transition-all group font-semibold text-left ${
            activeTab === 'bemorlar'
              ? 'bg-primary-container text-on-primary-container shadow-sm'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span aria-hidden="true" className="material-symbols-outlined mr-4 group-hover:scale-110 transition-transform">groups</span>
          <span className="font-geist text-sm uppercase font-semibold">{t.nav_patients}</span>
        </button>

        <button
          onClick={() => setActiveTab('arxiv')}
          aria-current={activeTab === 'arxiv' ? 'page' : undefined}
          className={`w-full flex items-center px-4 py-3 rounded-xl transition-all group font-semibold text-left ${
            activeTab === 'arxiv'
              ? 'bg-primary-container text-on-primary-container shadow-sm'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span aria-hidden="true" className="material-symbols-outlined mr-4 group-hover:scale-110 transition-transform">folder_zip</span>
          <span className="font-geist text-sm uppercase font-semibold">{t.nav_archive}</span>
        </button>

        <button
          onClick={() => setActiveTab('statistika')}
          aria-current={activeTab === 'statistika' ? 'page' : undefined}
          className={`w-full flex items-center px-4 py-3 rounded-xl transition-all group font-semibold text-left ${
            activeTab === 'statistika'
              ? 'bg-primary-container text-on-primary-container shadow-sm'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span aria-hidden="true" className="material-symbols-outlined mr-4 group-hover:scale-110 transition-transform">monitoring</span>
          <span className="font-geist text-sm uppercase font-semibold">{t.nav_stats}</span>
        </button>

        <button
          onClick={() => setActiveTab('tariflar')}
          aria-current={activeTab === 'tariflar' ? 'page' : undefined}
          className={`w-full flex items-center px-4 py-3 rounded-xl transition-all group font-semibold text-left ${
            activeTab === 'tariflar'
              ? 'bg-primary-container text-on-primary-container shadow-sm'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span aria-hidden="true" className="material-symbols-outlined mr-4 group-hover:scale-110 transition-transform">payments</span>
          <span className="font-geist text-sm uppercase font-semibold">{t.nav_pricing}</span>
        </button>

        <button
          onClick={() => setActiveTab('yo\'riqnoma')}
          aria-current={activeTab === 'yo\'riqnoma' ? 'page' : undefined}
          className={`w-full flex items-center px-4 py-3 rounded-xl transition-all group font-semibold text-left ${
            activeTab === 'yo\'riqnoma'
              ? 'bg-primary-container text-on-primary-container shadow-sm'
              : 'text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface'
          }`}
        >
          <span aria-hidden="true" className="material-symbols-outlined mr-4 group-hover:scale-110 transition-transform">menu_book</span>
          <span className="font-geist text-sm uppercase font-semibold">{t.nav_analytics}</span>
        </button>
      </nav>
    </aside>
    </>
  );
}
