import React from 'react';
import { translations } from '../i18n';

const ICONS = ['cloud_upload', 'layers', 'smart_toy', 'assignment_turned_in'];

export default function GuideView({ lang = 'uz' }) {
  const t = translations[lang] || translations.uz;

  return (
    <div className="flex-1 flex flex-col gap-6">
      {/* Page Header */}
      <div className="flex items-center justify-between bg-surface-container-low px-8 py-4 rounded-3xl relative overflow-hidden">
        <div className="absolute inset-0 bg-gradient-to-r from-primary/5 to-transparent pointer-events-none"></div>
        <div className="flex items-center gap-4 relative z-10">
          <span aria-hidden="true" className="material-symbols-outlined text-primary text-[32px] font-light">menu_book</span>
          <div className="flex flex-col">
            <span className="font-geist text-xl font-bold text-on-surface">{t.gd_title}</span>
            <span className="text-xs text-on-surface-variant font-medium">{t.gd_subtitle}</span>
          </div>
        </div>
      </div>

      {/* Guide Steps Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 flex-1">
        {t.gd_steps.map(([title, description, detail], idx) => (
          <div key={idx} className="bg-surface-container-lowest rounded-[2rem] p-6 border border-outline-variant/20 shadow-sm flex flex-col gap-4 hover:border-primary/20 hover:shadow-md transition-all group relative overflow-hidden">
            <div className="absolute -top-4 -right-4 text-primary/5 text-9xl font-extrabold select-none font-geist group-hover:text-primary/10 transition-colors">
              0{idx + 1}
            </div>
            
            <div className="flex items-center gap-4">
              <div className="w-12 h-12 rounded-2xl bg-primary/10 text-primary flex items-center justify-center group-hover:scale-110 transition-transform">
                <span aria-hidden="true" className="material-symbols-outlined text-[24px]">{ICONS[idx]}</span>
              </div>
              <h3 className="font-geist text-base font-bold text-on-surface">{title}</h3>
            </div>
            
            <p className="text-sm text-on-surface-variant leading-relaxed">
              {description}
            </p>
            
            <div className="mt-auto pt-4 border-t border-outline-variant/10 text-xs text-on-surface/70 leading-relaxed font-medium bg-surface-container-low/40 p-3.5 rounded-xl">
              {detail}
            </div>
          </div>
        ))}
      </div>

      {/* Health Standard Info Card */}
      <div className="bg-surface-container-high rounded-3xl p-6 border border-outline-variant/40 flex flex-col sm:flex-row gap-4 items-center justify-between">
        <div className="flex items-center gap-3">
          <span aria-hidden="true" className="material-symbols-outlined text-primary text-[28px]">shield</span>
          <div className="flex flex-col">
            <span className="text-xs font-bold text-on-surface">{t.gd_data_title}</span>
            <span className="text-[11px] text-on-surface-variant">{t.gd_data_text}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
