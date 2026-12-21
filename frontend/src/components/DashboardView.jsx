import React, { useState, useEffect, useRef } from 'react';
import { getPathologyTranslation, translations } from '../i18n';
import { apiFetch, errorText } from '../api';

const FILE_TYPES = ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.dcm', '.dicom', '.pdf'];
const MAX_FILE_BYTES = 50 * 1024 * 1024; // same limit as the server

// The protocol answers are light Markdown: show headings and bold text without their marks
const plainText = (text) => text.split(/^###\s+(.*)$|\*\*(.+?)\*\*/gm).map((part, i) =>
  part === undefined ? null : i % 3 === 0 ? part : <strong key={i}>{part}</strong>);

export default function DashboardView({ onUploadSuccess, lang = 'uz' }) {
  const t = translations[lang] || translations.uz;
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState('');
  const [formError, setFormError] = useState('');

  // Patient Modal & Search State
  const [pendingFile, setPendingFile] = useState(null);
  const [showModal, setShowModal] = useState(false);
  const [firstName, setFirstName] = useState('');
  const [lastName, setLastName] = useState('');
  const [age, setAge] = useState('');
  const [gender, setGender] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [selectedPatientId, setSelectedPatientId] = useState(null);

  const [chatMessages, setChatMessages] = useState([]); // the greeting is rendered separately, in the current language
  const [chatInput, setChatInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const fileInputRef = useRef(null);
  const chatListRef = useRef(null);
  const chatBusy = useRef(false); // state alone is too slow to stop a double click

  // A file dropped beside the drop zone would otherwise replace the whole app in the browser
  useEffect(() => {
    const ignore = (e) => e.preventDefault();
    window.addEventListener('dragover', ignore);
    window.addEventListener('drop', ignore);
    return () => {
      window.removeEventListener('dragover', ignore);
      window.removeEventListener('drop', ignore);
    };
  }, []);

  // Bring the start of the newest message into view by scrolling the list only, not the page
  useEffect(() => {
    const list = chatListRef.current;
    const newest = list?.lastElementChild;
    if (newest) list.scrollTo({ top: newest.offsetTop - list.offsetTop, behavior: 'smooth' });
  }, [chatMessages, isTyping]);

  // Search existing patients when first_name or last_name changes
  useEffect(() => {
    const query = `${lastName} ${firstName}`.trim();
    if (!query) {
      setSearchResults([]);
      return;
    }
    let stale = false; // a slow answer to an earlier query must not replace a newer one
    const timer = setTimeout(async () => {
      try {
        const res = await apiFetch(`/api/patients/search?q=${encodeURIComponent(query)}`);
        if (res.ok) {
          const data = await res.json();
          if (!stale) setSearchResults(data);
        }
      } catch (e) {
        console.error('Patient search failed:', e);
      }
    }, 250);

    return () => {
      stale = true;
      clearTimeout(timer);
    };
  }, [firstName, lastName]);

  // File Selection Handlers
  const handleFileSelected = (file) => {
    if (!file) return;
    const name = file.name.toLowerCase();
    const problem = !FILE_TYPES.some((ext) => name.endsWith(ext)) ? t.err_file_type
      : file.size === 0 ? t.err_file_empty
      : file.size > MAX_FILE_BYTES ? t.err_file_size : '';
    setUploadError(problem);
    setPendingFile(problem ? null : file);
    if (problem) return;
    // Start clean: a patient picked for an earlier, cancelled file must not receive this one
    setFirstName('');
    setLastName('');
    setAge('');
    setGender('');
    setSelectedPatientId(null);
    setFormError('');
    setShowModal(true);
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
    e.target.value = ''; // so that choosing the same file again still counts as a change
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  };

  const closeModal = () => setShowModal(false);

  useEffect(() => {
    if (!showModal) return;
    const onKey = (e) => e.key === 'Escape' && closeModal();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showModal]);

  const startAnalysis = async () => {
    if (!pendingFile) return;
    if (!selectedPatientId) {
      const years = Number(age);
      if (!firstName.trim() || !lastName.trim()) return setFormError(t.up_need_name);
      if (age === '' || !Number.isInteger(years) || years < 0 || years > 130) return setFormError(t.up_need_age);
      if (!gender) return setFormError(t.up_need_gender);
    }
    setShowModal(false);
    setUploadError('');
    setIsUploading(true);

    const formData = new FormData();
    formData.append('file', pendingFile);
    if (selectedPatientId) {
      formData.append('existing_patient_id', selectedPatientId);
    } else {
      formData.append('first_name', firstName);
      formData.append('last_name', lastName);
      formData.append('age', age);
      formData.append('gender', gender);
    }

    try {
      const response = await apiFetch('/api/upload', {
        method: 'POST',
        body: formData
      });
      if (response.ok) {
        onUploadSuccess(await response.json());
        return;
      }
      setUploadError(`${t.up_failed}: ${await errorText(response, t)}`);
    } catch {
      setUploadError(`${t.up_failed}: ${t.err_network}`);
    }
    setIsUploading(false);
  };

  // Chat Handlers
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
          diagnosis: 'Norma',
          patient_id: 'NO_PATIENT',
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
    <div className="flex-1 flex flex-col gap-6 relative">
      
      {/* PATIENT DEMOGRAPHIC & MATCHING MODAL */}
      {showModal && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div role="dialog" aria-modal="true" aria-labelledby="patient-modal-title" className="bg-surface-container-lowest rounded-3xl p-4 sm:p-6 shadow-2xl max-w-xl w-full border border-outline-variant/30 flex flex-col gap-5 max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-surface-container-high pb-3">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 shrink-0 rounded-full bg-primary/10 flex items-center justify-center text-primary">
                  <span aria-hidden="true" className="material-symbols-outlined">badge</span>
                </div>
                <div>
                  <h3 id="patient-modal-title" className="font-geist text-lg font-bold text-on-surface">{t.modal_card_title}</h3>
                  <p className="text-xs text-on-surface-variant">{t.modal_card_subtitle}</p>
                  <p className="text-xs text-on-surface-variant break-all">{t.up_file}: <b>{pendingFile?.name}</b></p>
                </div>
              </div>
              <button 
                type="button"
                onClick={closeModal}
                aria-label={t.btn_close}
                className="w-8 h-8 shrink-0 rounded-full cursor-pointer hover:bg-surface-container-high flex items-center justify-center text-on-surface-variant"
              >
                <span aria-hidden="true" className="material-symbols-outlined text-[20px]">close</span>
              </button>
            </div>

            {/* Existing Patient Match Notification */}
            {searchResults.length > 0 && (
              <div className="p-4 bg-primary/5 border border-primary/20 rounded-2xl flex flex-col gap-3">
                <span className="text-xs font-bold text-primary flex items-center gap-1.5">
                  <span aria-hidden="true" className="material-symbols-outlined text-[18px]">find_replace</span>
                  {t.modal_match_found} ({searchResults.length}):
                </span>

                <div className="space-y-2 max-h-40 overflow-y-auto">
                  {searchResults.map((pat) => {
                    const isSelected = selectedPatientId === pat.id;
                    return (
                      <button
                        key={pat.id}
                        type="button"
                        aria-pressed={isSelected}
                        onClick={() => { setSelectedPatientId(isSelected ? null : pat.id); setFormError(''); }}
                        className={`w-full p-3 rounded-xl border text-left cursor-pointer transition-all flex items-center justify-between ${
                          isSelected
                            ? 'bg-primary text-white border-primary shadow-sm'
                            : 'bg-white hover:bg-surface-container border-outline-variant/30 text-on-surface'
                        }`}
                      >
                        <div className="flex flex-col">
                          <span className="text-xs font-bold">{pat.name} ({pat.age}, {pat.gender === 'Ayol' ? t.gender_female : t.gender_male})</span>
                          <span className={`text-[10px] ${isSelected ? 'text-white/80' : 'text-on-surface-variant'}`}>
                            ID: {pat.id} • {t.up_scans}: {pat.scan_count} • {getPathologyTranslation(pat.last_diagnosis, lang)}
                          </span>
                        </div>
                        <span aria-hidden="true" className="material-symbols-outlined text-[20px]">
                          {isSelected ? 'check_circle' : 'radio_button_unchecked'}
                        </span>
                      </button>
                    );
                  })}
                </div>

                <div className="flex items-center justify-between text-[11px] pt-1 text-on-surface-variant font-medium">
                  <span>{t.modal_ask_select_existing}</span>
                  {selectedPatientId && (
                    <button
                      type="button"
                      onClick={() => setSelectedPatientId(null)}
                      className="cursor-pointer text-primary font-bold hover:underline"
                    >
                      {t.modal_create_new}
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Inputs Form (Disabled if existing patient is selected) */}
            <fieldset disabled={!!selectedPatientId} className={`space-y-4 transition-opacity ${selectedPatientId ? 'opacity-50' : ''}`}>
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label htmlFor="up-last_name" className="text-xs font-bold text-on-surface-variant mb-1 block">{t.label_last_name}</label>
                  <input
                    id="up-last_name"
                    type="text"
                    value={lastName}
                    onChange={(e) => setLastName(e.target.value)}
                    placeholder={t.placeholder_last_name}
                    className="w-full bg-surface-container-low border border-outline-variant/40 rounded-xl px-3.5 py-2.5 text-xs focus:ring-2 focus:ring-primary/20 outline-none text-on-surface"
                  />
                </div>
                <div>
                  <label htmlFor="up-first_name" className="text-xs font-bold text-on-surface-variant mb-1 block">{t.label_first_name}</label>
                  <input
                    id="up-first_name"
                    type="text"
                    value={firstName}
                    onChange={(e) => setFirstName(e.target.value)}
                    placeholder={t.placeholder_first_name}
                    className="w-full bg-surface-container-low border border-outline-variant/40 rounded-xl px-3.5 py-2.5 text-xs focus:ring-2 focus:ring-primary/20 outline-none text-on-surface"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label htmlFor="up-age" className="text-xs font-bold text-on-surface-variant mb-1 block">{t.label_age}</label>
                  <input
                    id="up-age"
                    type="number"
                    min="0"
                    max="130"
                    value={age}
                    onChange={(e) => setAge(e.target.value)}
                    className="w-full bg-surface-container-low border border-outline-variant/40 rounded-xl px-3.5 py-2.5 text-xs focus:ring-2 focus:ring-primary/20 outline-none text-on-surface"
                  />
                </div>
                <div>
                  <label htmlFor="up-gender" className="text-xs font-bold text-on-surface-variant mb-1 block">{t.label_gender}</label>
                  <select
                    id="up-gender"
                    value={gender}
                    onChange={(e) => setGender(e.target.value)}
                    className="w-full bg-surface-container-low border border-outline-variant/40 rounded-xl px-3.5 py-2.5 text-xs focus:ring-2 focus:ring-primary/20 outline-none text-on-surface cursor-pointer"
                  >
                    <option value="" disabled>{t.gender_choose}</option>
                    <option value="Erkak">{t.gender_male}</option>
                    <option value="Ayol">{t.gender_female}</option>
                  </select>
                </div>
              </div>
            </fieldset>

            {formError && <p role="alert" className="text-xs font-semibold text-error">{formError}</p>}

            <div className="flex items-center justify-end gap-3 border-t border-surface-container-high pt-4">
              <button
                type="button"
                onClick={closeModal}
                className="px-5 py-2.5 bg-surface-container-high text-on-surface rounded-xl text-xs font-bold hover:bg-surface-container transition-all cursor-pointer"
              >
                {t.btn_cancel}
              </button>
              <button
                type="button"
                onClick={startAnalysis}
                className="px-6 py-2.5 bg-primary text-white rounded-xl text-xs font-bold hover:bg-primary-container transition-all shadow-md flex items-center gap-2 cursor-pointer"
              >
                <span aria-hidden="true" className="material-symbols-outlined text-[18px]">psychology</span> {t.btn_start_analysis}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* STATE A: UPLOAD PANEL */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 flex-1 items-stretch">
        {/* Left: Upload Zone */}
        <div className="lg:col-span-8 flex flex-col gap-4">
          {uploadError && (
            <div role="alert" className="p-4 bg-error/10 border border-error/20 text-error rounded-2xl text-sm font-medium flex items-center gap-3">
              <span aria-hidden="true" className="material-symbols-outlined text-[20px]">error</span>
              <span className="flex-1">{uploadError}</span>
              {pendingFile && (
                <button type="button" onClick={() => setShowModal(true)} className="font-bold underline cursor-pointer">
                  {t.up_retry}
                </button>
              )}
            </div>
          )}
          {isUploading ? (
            <div className="flex-1 bg-surface-container-lowest rounded-[2rem] shadow-xl p-6 sm:p-10 flex flex-col items-center justify-center min-h-[460px] border border-outline-variant/30">
              <div role="status" className="flex flex-col items-center gap-4 text-center">
                <div className="w-16 h-16 border-4 border-primary border-t-transparent rounded-full animate-spin"></div>
                <h3 className="font-geist text-lg font-bold text-on-surface mt-2">{t.up_working}</h3>
              </div>
            </div>
          ) : (
            <div
              id="dropzone"
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current.click()}
              className={`flex-1 bg-surface-container-lowest rounded-[2rem] shadow-xl p-6 sm:p-10 flex flex-col items-center justify-center min-h-[460px] border-2 border-dashed transition-all relative overflow-hidden group cursor-pointer ${
                isDragging
                  ? 'border-primary bg-primary/5'
                  : 'border-primary/20 hover:border-primary/40'
              }`}
            >
              <div className="absolute inset-0 bg-primary/5 opacity-0 group-hover:opacity-100 transition-all duration-300 pointer-events-none"></div>
              <div className="relative z-10 flex flex-col items-center text-center max-w-lg mx-auto">
                <div className="w-24 h-24 rounded-full bg-primary-container/10 flex items-center justify-center mb-8 group-hover:scale-110 transition-transform duration-500">
                  <span aria-hidden="true" className="material-symbols-outlined text-primary text-[48px] animate-bounce" style={{ animationDuration: '3s' }}>
                    cloud_upload
                  </span>
                </div>
                <h2 className="font-geist text-2xl font-bold text-on-surface mb-3">{t.dash_dropzone_title}</h2>
                <p className="text-sm text-on-surface-variant mb-8 leading-relaxed">
                  {t.dash_dropzone_desc}
                </p>

                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    fileInputRef.current.click();
                  }}
                  className="bg-primary text-white text-sm font-semibold px-8 py-3.5 rounded-full flex items-center gap-3 hover:bg-primary-container transition-all shadow-md cursor-pointer"
                >
                  <span aria-hidden="true" className="material-symbols-outlined text-[18px]">upload</span> {t.dash_btn_select_file}
                </button>
                <input
                  ref={fileInputRef}
                  accept={FILE_TYPES.join(',')}
                  className="hidden"
                  id="file-input"
                  type="file"
                  onChange={handleFileChange}
                />

                <div className="flex items-center gap-2 text-on-surface-variant/70 mt-10">
                  <span aria-hidden="true" className="material-symbols-outlined text-[16px]">lock</span>
                  <span className="text-[11px] font-medium tracking-wide">{t.dash_privacy_notice}</span>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right: Chatbot Welcome Context */}
        {/* On wide screens the panel is as tall as the drop zone: a long answer scrolls inside it */}
        <div className="lg:col-span-4 relative">
          <div className="bg-surface-container-lowest rounded-[2rem] shadow-lg p-6 flex flex-col h-[560px] lg:h-auto lg:absolute lg:inset-0 border border-primary/10">
            {/* Chatbot Header */}
            <div className="flex items-center gap-3 mb-6 pb-4 border-b border-surface-container-high">
              <div className="w-10 h-10 shrink-0 rounded-full bg-primary/10 flex items-center justify-center text-primary">
                <span aria-hidden="true" className="material-symbols-outlined">smart_toy</span>
              </div>
              <div className="flex flex-col">
                <span className="text-sm font-bold text-on-surface">{t.proto_name}</span>
                <span className="text-[10px] text-on-surface-variant font-semibold">{t.proto_status}</span>
              </div>
            </div>

            {/* Chat Area Scrollable */}
            <div ref={chatListRef} aria-live="polite" className="flex-1 flex flex-col gap-4 overflow-y-auto mb-4 scrollbar-thin">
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
                    className={`p-3 rounded-2xl shadow-sm text-xs leading-relaxed whitespace-pre-wrap break-words ${
                      msg.sender === 'doctor'
                        ? 'bg-primary text-white rounded-tr-sm'
                        : msg.failed
                        ? 'bg-error/10 text-error rounded-tl-sm border border-error/20'
                        : 'bg-surface-container-low text-on-surface rounded-tl-sm border border-outline-variant/20'
                    }`}
                  >
                    {msg.sender === 'doctor' ? msg.text : plainText(msg.text)}
                  </div>
                </div>
              ))}

              {isTyping && (
                <div className="flex flex-col gap-1 items-start max-w-[85%]">
                  <span className="text-[9px] text-on-surface-variant ml-2 font-semibold font-geist">{t.proto_name}</span>
                  <div className="bg-surface-container-low p-3 rounded-2xl rounded-tl-sm border border-outline-variant/20 shadow-sm flex items-center gap-1.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-primary animate-bounce"></span>
                    <span className="w-1.5 h-1.5 rounded-full bg-primary animate-bounce" style={{ animationDelay: '0.2s' }}></span>
                    <span className="w-1.5 h-1.5 rounded-full bg-primary animate-bounce" style={{ animationDelay: '0.4s' }}></span>
                  </div>
                </div>
              )}
            </div>

            {/* Quick-Prompt Question Chips */}
            <div className="mb-3">
              <span className="text-[10px] font-bold text-on-surface-variant uppercase tracking-wider mb-1.5 block">
                {t.quick_prompts_title || "Tezkor Savollar:"}
              </span>
              <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto scrollbar-none pb-1">
                {(t.quick_prompts || []).map((promptText, pIdx) => (
                  <button
                    key={pIdx}
                    type="button"
                    onClick={() => sendChatMessage(promptText)}
                    disabled={isTyping}
                    className="text-[11px] font-medium px-2.5 py-1 rounded-full bg-surface-container-high hover:bg-primary/10 hover:text-primary hover:border-primary/30 border border-outline-variant/30 text-on-surface transition-all cursor-pointer shadow-2xs text-left disabled:opacity-50"
                  >
                    {promptText}
                  </button>
                ))}
              </div>
            </div>

            {/* Chat Input */}
            <div className="mt-auto">
              <form onSubmit={handleChatSubmit} className="relative flex items-center gap-2">
                <div className="relative flex-1">
                  <input
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    className="w-full bg-surface-container-high border-none rounded-full py-3.5 pl-4 pr-10 text-xs focus:ring-2 focus:ring-primary/20 outline-none placeholder:text-on-surface-variant/40"
                    placeholder={t.chat_placeholder}
                    aria-label={t.chat_placeholder}
                    type="text"
                    disabled={isUploading}
                  />
                </div>
                <button
                  type="submit"
                  disabled={isUploading || isTyping || !chatInput.trim()}
                  aria-label={t.btn_send}
                  className="w-10 h-10 bg-primary text-white rounded-full flex items-center justify-center shadow-md hover:bg-primary-container transition-colors disabled:opacity-50 cursor-pointer"
                >
                  <span aria-hidden="true" className="material-symbols-outlined text-[18px]">send</span>
                </button>
              </form>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
