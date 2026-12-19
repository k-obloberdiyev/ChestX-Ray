import React, { useEffect, useState } from 'react';
import { translations } from '../i18n';

export default function PricingView({ currentUser, lang = 'uz' }) {
  const t = translations[lang] || translations.uz;
  const [showContact, setShowContact] = useState(false);

  const price = (uzs) => `${uzs.toLocaleString(lang === 'en' ? 'en-US' : 'ru-RU')} UZS`;

  const plans = [
    {
      id: 'token',
      icon: 'description',
      iconBg: 'bg-teal-50 text-teal-600 border-teal-100',
      price: price(2000),
      priceSuffix: t.pr_per_token,
      highlight: false,
    },
    {
      id: 'saas',
      icon: 'account_balance_wallet',
      iconBg: 'bg-blue-600/40 text-white border-blue-400/30',
      price: price(1000000),
      priceSuffix: t.pr_per_month,
      highlight: true,
    },
    {
      id: 'uni',
      icon: 'hub',
      iconBg: 'bg-indigo-50 text-indigo-600 border-indigo-100',
      price: price(1000),
      priceSuffix: t.pr_per_token,
      highlight: false,
    },
  ];

  useEffect(() => {
    if (!showContact) return;
    const onKey = (e) => e.key === 'Escape' && setShowContact(false);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showContact]);

  return (
    <div className="flex-1 flex flex-col gap-8 pb-12 max-w-7xl mx-auto w-full">
      {/* Top Title */}
      <div className="flex flex-col items-center text-center gap-3 pt-4">
        <span className="bg-primary/10 text-primary px-4 py-1.5 rounded-full text-xs font-bold uppercase tracking-widest border border-primary/20">
          {t.pr_tag}
        </span>
        <h1 className="text-3xl lg:text-4xl font-bold font-geist text-on-surface tracking-tight">
          {t.pr_title}
        </h1>
        <p className="text-sm text-on-surface-variant max-w-2xl leading-relaxed">
          {t.pr_subtitle}
        </p>

        {/* Nothing here takes a payment */}
        <div className="mt-2 flex items-center gap-2 bg-amber-500/10 border border-amber-400/30 text-amber-800 px-5 py-2.5 rounded-2xl text-sm font-semibold">
          <span aria-hidden="true" className="material-symbols-outlined text-[20px]">info</span>
          {t.pr_notice}
        </div>
      </div>

      {/* Pricing Cards */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 lg:gap-8 items-stretch pt-4">
        {plans.map((plan) => (
          <div
            key={plan.id}
            className={`rounded-3xl p-8 shadow-lg flex flex-col justify-between transition-all relative ${
              plan.highlight
                ? 'bg-[#1e3a8a] text-white border border-blue-700/50 shadow-2xl transform hover:-translate-y-1'
                : 'bg-surface-container-lowest border border-outline-variant/30 hover:shadow-xl'
            }`}
          >
            <div>
              <div className={`w-12 h-12 rounded-2xl flex items-center justify-center mb-6 border ${plan.iconBg}`}>
                <span aria-hidden="true" className="material-symbols-outlined text-[24px]">{plan.icon}</span>
              </div>

              <h3 className={`text-xl font-bold font-geist mb-1 ${plan.highlight ? 'text-white' : 'text-on-surface'}`}>
                {t[`pr_${plan.id}_title`]}
              </h3>
              <p className={`text-xs mb-6 ${plan.highlight ? 'text-blue-200' : 'text-on-surface-variant'}`}>
                {t[`pr_${plan.id}_for`]}
              </p>

              <div className="mb-6">
                <div className="flex flex-wrap items-baseline gap-1 whitespace-nowrap">
                  <span className={`text-3xl font-bold font-geist ${plan.highlight ? 'text-white' : 'text-on-surface'}`}>
                    {plan.price}
                  </span>
                  <span className={`text-xs ${plan.highlight ? 'text-blue-200' : 'text-on-surface-variant'}`}>{plan.priceSuffix}</span>
                </div>
                <span className={`text-xs font-semibold block mt-1 ${plan.highlight ? 'text-blue-200' : 'text-primary'}`}>
                  {t[`pr_${plan.id}_note`]}
                </span>
              </div>

              <ul className={`space-y-3 text-xs mb-8 border-t pt-6 ${
                plan.highlight ? 'text-blue-50 border-blue-700/60' : 'text-on-surface border-outline-variant/20'
              }`}>
                {t[`pr_${plan.id}_features`].map((f) => (
                  <li key={f} className="flex items-center gap-2.5">
                    <span aria-hidden="true" className={`material-symbols-outlined text-[18px] ${plan.highlight ? 'text-teal-300' : 'text-teal-600'}`}>check_circle</span>
                    <span>{f}</span>
                  </li>
                ))}
              </ul>
            </div>

            <button
              onClick={() => setShowContact(true)}
              className={`w-full py-3.5 px-6 rounded-2xl text-xs font-bold transition-all cursor-pointer ${
                plan.highlight
                  ? 'bg-white hover:bg-blue-50 text-[#1e3a8a] shadow-md'
                  : 'bg-surface-container-high hover:bg-surface-container-highest text-on-surface shadow-sm'
              }`}
            >
              {t.pr_contact}
            </button>
          </div>
        ))}
      </div>

      {/* Current Subscription Status */}
      <div className="bg-surface-container-lowest rounded-3xl p-8 border border-outline-variant/30 shadow-md flex flex-col gap-6">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-full bg-primary/10 flex items-center justify-center text-primary">
            <span aria-hidden="true" className="material-symbols-outlined">analytics</span>
          </div>
          <div>
            <h2 className="text-lg font-bold text-on-surface font-geist">{t.pr_account}</h2>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="p-4 bg-surface-container-low rounded-2xl border border-outline-variant/20 flex flex-col gap-1">
            <span className="text-[11px] text-on-surface-variant font-medium">{t.pr_user}</span>
            <span className="text-base font-bold text-on-surface font-geist">{currentUser?.username || '—'}</span>
          </div>
          <div className="p-4 bg-surface-container-low rounded-2xl border border-outline-variant/20 flex flex-col gap-1">
            <span className="text-[11px] text-on-surface-variant font-medium">{t.pr_role}</span>
            <span className="text-base font-bold text-on-surface font-geist">{currentUser?.role || '—'}</span>
          </div>
          <div className="p-4 bg-surface-container-low rounded-2xl border border-outline-variant/20 flex flex-col gap-1">
            <span className="text-[11px] text-on-surface-variant font-medium">{t.pr_access}</span>
            <span className={`text-base font-bold font-geist ${currentUser?.is_subscribed ? 'text-success' : 'text-on-surface-variant'}`}>
              {currentUser?.is_subscribed ? t.pr_active : t.pr_inactive}
            </span>
          </div>
        </div>
      </div>

      {/* Contact Modal */}
      {showContact && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div role="dialog" aria-modal="true" aria-labelledby="contact-title" className="bg-surface-container-lowest rounded-3xl p-8 shadow-2xl max-w-md w-full border border-outline-variant/30 flex flex-col items-center text-center gap-5">
            <div className="w-16 h-16 rounded-full bg-primary/10 flex items-center justify-center text-primary">
              <span aria-hidden="true" className="material-symbols-outlined text-[36px]">schedule_send</span>
            </div>
            <h3 id="contact-title" className="text-xl font-bold font-geist text-on-surface">{t.pr_contact_title}</h3>
            <p className="text-sm text-on-surface-variant leading-relaxed">
              {t.pr_contact_text}
            </p>
            <div className="flex flex-col gap-2 w-full">
              <a
                href="mailto:avicennaai@clinic.uz"
                className="flex items-center justify-center gap-2 px-5 py-3 bg-primary text-white rounded-2xl text-sm font-bold hover:bg-primary-container transition"
              >
                <span aria-hidden="true" className="material-symbols-outlined text-[18px]">email</span>
                avicennaai@clinic.uz
              </a>
              <a
                href="https://t.me/avicennaai"
                target="_blank"
                rel="noreferrer"
                className="flex items-center justify-center gap-2 px-5 py-3 bg-surface-container-high text-on-surface rounded-2xl text-sm font-bold hover:bg-surface-container-highest transition"
              >
                <span aria-hidden="true" className="material-symbols-outlined text-[18px]">send</span>
                Telegram: @avicennaai
              </a>
            </div>
            <button
              onClick={() => setShowContact(false)}
              className="text-xs text-on-surface-variant hover:text-on-surface transition cursor-pointer"
            >
              {t.btn_close}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
