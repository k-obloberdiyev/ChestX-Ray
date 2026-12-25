import React, { useEffect, useState } from 'react';
import { translations } from '../i18n';
import { apiFetch } from '../api';
import XrayChat from './XrayChat';

// The chat that looks at the X-ray. The protocol assistant was taken off the pages on 2026-12-25: its texts give two
// different roflumilast doses, and it answered a question about a child with adult doses.
export default function ChatPanel({ patient, scans, scanIndex, activeScan, lang }) {
  const t = translations[lang] || translations.uz;
  const [status, setStatus] = useState(null);

  // Asked again after an error and on request: the model server can go away or come back.
  const loadStatus = () => apiFetch('/api/xray-chat/status')
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))
    .catch((err) => ({ available: false, reason: err.message, question_groups: [], questions: [] }))
    .then(setStatus);
  useEffect(() => { loadStatus(); }, []);

  return (
    <div className="bg-surface-container-lowest rounded-[2rem] shadow-lg flex flex-col border border-primary/10 h-[560px] overflow-hidden">
      <div className="p-3 bg-primary text-white flex flex-col gap-1">
        <span className="text-sm font-bold text-center">{t.xchat_tab_xray}</span>
        <span className="text-[10px] text-center">{t.xchat_banner}</span>
      </div>
      <XrayChat
        key={`${patient.id}/${activeScan.scan_id}`}
        patientId={patient.id}
        scanId={activeScan.scan_id}
        hasPrevious={scanIndex + 1 < scans.length}
        status={status}
        onRefresh={loadStatus}
        lang={lang}
      />
    </div>
  );
}
