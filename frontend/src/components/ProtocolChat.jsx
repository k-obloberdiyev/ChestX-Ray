import React, { useEffect, useRef, useState } from 'react';
import { translations } from '../i18n';
import { apiFetch } from '../api';

// Treatment-protocol questions. This assistant never sees the X-ray: it gets the text and the diagnosis name.
export default function ProtocolChat({ patient, activeScan, lang }) {
  const t = translations[lang] || translations.uz;
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const chatListRef = useRef(null);
  const chatBusy = useRef(false); // state alone is too slow to stop a double click

  // Bring the start of the newest message into view by scrolling the list only, not the page
  useEffect(() => {
    const list = chatListRef.current;
    const newest = list?.lastElementChild;
    if (newest) list.scrollTo({ top: newest.offsetTop - list.offsetTop, behavior: 'smooth' });
  }, [chatMessages, isTyping]);

  const sendChatMessage = async (msgText) => {
    if (!msgText.trim() || chatBusy.current) return;
    chatBusy.current = true;
    setChatMessages((prev) => [...prev, { sender: 'doctor', text: msgText }]);
    setChatInput('');
    setIsTyping(true);
    try {
      const res = await apiFetch('/api/chat', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          message: msgText,
          diagnosis: activeScan.diagnosis,
          patient_id: patient.id,
          lang
        })
      });

      if (!res.ok) throw new Error(res.statusText);
      const data = await res.json();
      setChatMessages((prev) => [...prev, { sender: 'ai', text: data.message }]);
    } catch {
      setChatMessages((prev) => [...prev, { sender: 'ai', text: t.proto_failed, failed: true }]);
      setChatInput((typed) => typed || msgText);
    }
    chatBusy.current = false;
    setIsTyping(false);
  };

  const handleChatSubmit = (e) => {
    e.preventDefault();
    sendChatMessage(chatInput);
  };

  return (
    <>
      {/* Messaging Thread */}
      <div ref={chatListRef} aria-live="polite" className="flex-1 p-4 overflow-y-auto space-y-4 bg-surface-container-low/30 scrollbar-thin">
        {[{ sender: 'ai', text: t.proto_greeting }, ...chatMessages].map((msg, idx) => (
          <div
            key={idx}
            className={`flex flex-col gap-1 max-w-[85%] ${
              msg.sender === 'doctor' ? 'self-end items-end ml-auto' : 'items-start'
            }`}
          >
            <span className="text-[9px] text-on-surface-variant ml-2 font-semibold font-geist">
              {msg.sender === 'doctor' ? t.proto_you : t.proto_name}
            </span>
            <div
              className={`p-3.5 rounded-2xl shadow-sm text-xs leading-relaxed whitespace-pre-wrap ${
                msg.sender === 'doctor'
                  ? 'bg-primary text-white rounded-tr-sm'
                  : msg.failed
                  ? 'bg-error/10 text-error rounded-tl-sm border border-error/20'
                  : 'bg-white text-on-surface rounded-tl-sm border border-outline-variant/30 space-y-1'
              }`}
            >
              {msg.sender === 'doctor' ? (
                msg.text
              ) : (
                msg.text.split('\n').map((line, idx) => {
                  if (line.startsWith('### ')) {
                    return (
                      <h4 key={idx} className="font-bold text-xs text-primary mt-2 mb-1 border-b border-outline-variant/20 pb-0.5 font-geist">
                        {line.replace('### ', '')}
                      </h4>
                    );
                  }
                  const parts = line.split(/(\*\*.*?\*\*)/g);
                  return (
                    <div key={idx} className={line.trim() === '' ? 'h-1.5' : 'my-0.5'}>
                      {parts.map((part, pIdx) =>
                        part.startsWith('**') && part.endsWith('**') ? (
                          <strong key={pIdx} className="font-bold text-on-surface">{part.slice(2, -2)}</strong>
                        ) : (
                          part
                        )
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        ))}

        {isTyping && (
          <div className="flex flex-col gap-1 items-start max-w-[85%]">
            <span className="text-[9px] text-on-surface-variant ml-2 font-semibold">{t.proto_name}</span>
            <div className="bg-white p-3 rounded-2xl rounded-tl-sm border border-outline-variant/30 shadow-sm flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-primary animate-bounce"></span>
              <span className="w-1.5 h-1.5 rounded-full bg-primary animate-bounce" style={{ animationDelay: '0.2s' }}></span>
              <span className="w-1.5 h-1.5 rounded-full bg-primary animate-bounce" style={{ animationDelay: '0.4s' }}></span>
            </div>
          </div>
        )}
      </div>

      {/* Chat Input */}
      <div className="p-3 bg-surface-container-low border-t border-outline-variant/30 flex flex-col gap-2">
        {/* Quick Prompts */}
        <div className="flex flex-wrap gap-1 max-h-20 overflow-y-auto scrollbar-none">
          {(t.quick_prompts || []).map((promptText, pIdx) => (
            <button
              key={pIdx}
              type="button"
              disabled={isTyping}
              onClick={() => sendChatMessage(promptText)}
              className="disabled:opacity-50 text-[10px] font-medium px-2 py-0.5 rounded-full bg-white hover:bg-primary/10 hover:text-primary border border-outline-variant/30 text-on-surface transition-all cursor-pointer whitespace-nowrap"
            >
              {promptText}
            </button>
          ))}
        </div>

        <form onSubmit={handleChatSubmit} className="relative flex items-center gap-2">
          <div className="relative flex-1">
            <input
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              className="w-full bg-white border border-outline-variant/40 rounded-full py-2.5 pl-4 pr-10 text-xs focus:outline-none focus:ring-1 focus:ring-primary/40 text-on-surface placeholder:text-on-surface-variant/45"
              placeholder={t.chat_placeholder}
              aria-label={t.chat_placeholder}
              type="text"
            />
          </div>
          <button
            type="submit"
            disabled={isTyping || !chatInput.trim()}
            aria-label={t.btn_send}
            className="disabled:opacity-50 w-9 h-9 bg-primary text-white rounded-full flex items-center justify-center shadow-md hover:bg-primary-container transition-all cursor-pointer"
          >
            <span aria-hidden="true" className="material-symbols-outlined text-[16px]">send</span>
          </button>
        </form>
      </div>
    </>
  );
}
