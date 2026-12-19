import React, { useEffect, useState } from 'react';
import { translations } from '../i18n';
import { apiFetch } from '../api';
import XrayChat from './XrayChat';
import ProtocolChat from './ProtocolChat';

// Two assistants that must not be confused: one looks at the X-ray, the other only knows the protocols.
export default function ChatPanel({ patient, scans, scanIndex, activeScan, lang }) {
  const t = translations[lang] || translations.uz;
  const [status, setStatus] = useState(null);
  const [chosen, setChosen] = useState(null);
  const mode = chosen || 'xray';

  // Asked again when the tab is opened, after an error and on request: the model server can go away or come back.
  const loadStatus = () => apiFetch('/api/xray-chat/status')
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))
    .catch((err) => ({ available: false, reason: err.message, question_groups: [], questions: [] }))
    .then((s) => {
      setStatus(s);
      setChosen((tab) => tab || (s.available ? 'xray' : 'protocol')); // the first reply picks the tab, later ones never move it
    });
  useEffect(() => { loadStatus(); }, []);

  return (
    <div className="bg-surface-container-lowest rounded-[2rem] shadow-lg flex flex-col border border-primary/10 h-[560px] overflow-hidden">
      <div className="p-3 bg-primary text-white flex flex-col gap-2">
        <div role="tablist" className="grid grid-cols-2 gap-1 rounded-full bg-white/20 p-1 text-xs font-semibold">
          {[['xray', t.xchat_tab_xray], ['protocol', t.xchat_tab_protocol]].map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={mode === key}
              onClick={() => { setChosen(key); if (key === 'xray' && mode !== 'xray') loadStatus(); }}
              className={`rounded-full py-1.5 cursor-pointer ${mode === key ? 'bg-white text-primary' : 'text-white'}`}
            >
              {label}
            </button>
          ))}
        </div>
        <span className="text-[10px] text-center">{mode === 'xray' ? t.xchat_banner : t.xchat_protocol_banner}</span>
      </div>
      {/* Both stay mounted so switching tabs keeps each conversation */}
      <div className={mode === 'xray' ? 'contents' : 'hidden'}>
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
      <div className={mode === 'protocol' ? 'contents' : 'hidden'}>
        <ProtocolChat key={`${patient.id}/${activeScan.scan_id}`} patient={patient} activeScan={activeScan} lang={lang} />
      </div>
    </div>
  );
}
