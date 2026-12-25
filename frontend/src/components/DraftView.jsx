import React, { useEffect, useMemo, useRef, useState } from 'react';
import { getPathologyTranslation, translations } from '../i18n';
import { apiFetch, errorText, remoteAccepted } from '../api';
import RemoteConsent from './RemoteConsent';

// Draft report (research): current + optional prior X-ray -> draft Findings/Impression, boxes,
// Grad-CAM, and (with flags_enabled) flags where the classifier and the draft disagree. Nothing here is stored.

const splitSentences = (text) => (text || '').split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter(Boolean);

// A sentence and a box belong together when every meaningful word of the box label is in the sentence.
const linked = (sentence, box) => {
  const words = box.label.toLowerCase().split(/[^a-z]+/).filter((w) => w.length > 3);
  const s = sentence.toLowerCase();
  return words.length > 0 && words.every((w) => s.includes(w));
};

// The browser's own file button is always in the browser's language, so it is hidden behind ours
function FileField({ label, onChange, required, disabled, t }) {
  const [name, setName] = useState('');
  return (
    <label className="flex flex-col gap-1.5 text-xs font-semibold text-on-surface-variant">
      {label}
      <input
        type="file"
        accept=".png,.jpg,.jpeg,.dcm,.dicom,.pdf,.webp,.bmp,.tif,.tiff"
        required={required}
        disabled={disabled}
        onChange={(e) => {
          const file = e.target.files?.[0] || null;
          setName(file?.name || '');
          onChange(file);
        }}
        className="sr-only peer"
      />
      <span className="flex items-center gap-3 min-w-0 rounded-xl cursor-pointer peer-focus-visible:ring-2 peer-focus-visible:ring-primary peer-disabled:opacity-60 peer-disabled:cursor-default">
        <span className="shrink-0 py-2 px-3 rounded-xl bg-primary/10 text-primary">{t.file_choose}</span>
        <span className="truncate font-normal">{name || t.file_none}</span>
      </span>
    </label>
  );
}

const draftText = (report) => `FINDINGS: ${report.findings}\nIMPRESSION: ${report.impression}`;

export default function DraftView({ lang = 'uz' }) {
  const t = translations[lang] || translations.uz;
  const [status, setStatus] = useState(null);
  const [allScores, setAllScores] = useState(false);
  const [current, setCurrent] = useState(null);
  const [prior, setPrior] = useState(null);
  const [indication, setIndication] = useState('');
  const [priorReport, setPriorReport] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [camTarget, setCamTarget] = useState('');
  const [camUrl, setCamUrl] = useState(null);
  const [camBusy, setCamBusy] = useState(false);
  const camRequest = useRef(0); // only the newest Grad-CAM answer may be shown
  const [noPreview, setNoPreview] = useState(false);
  const [copied, setCopied] = useState('');
  const [active, setActive] = useState(null); // {kind: 'sentence' | 'box', key}
  const [editing, setEditing] = useState(false);
  const [editedText, setEditedText] = useState('');
  const [accepted, setAccepted] = useState(remoteAccepted());

  useEffect(() => {
    apiFetch('/api/draft/status').then((r) => (r.ok ? r.json() : null)).then(setStatus).catch(() => {});
  }, []);

  // Preview of the uploaded X-ray (browsers can't show DICOM/PDF; Grad-CAM still works for those)
  useEffect(() => {
    if (!current) return setImageUrl(null);
    setNoPreview(false);
    const url = URL.createObjectURL(current);
    setImageUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [current]);

  useEffect(() => () => camUrl && URL.revokeObjectURL(camUrl), [camUrl]);

  const needsConsent = status?.remote && !accepted;
  const report = result?.report;
  const boxes = report?.boxes || [];
  const sections = useMemo(
    () => (report ? [
      { key: 'findings', title: t.draft_findings, sentences: splitSentences(report.findings) },
      { key: 'impression', title: t.draft_impression, sentences: splitSentences(report.impression) },
    ] : []),
    [report, t],
  );

  const clearResult = () => {
    camRequest.current++;
    setCamBusy(false);
    setError('');
    setResult(null);
    setCamUrl(null);
    setActive(null);
    setEditing(false);
    setCopied('');
  };

  // The old scores belong to the old X-ray: never show them next to the new one
  const changeCurrent = (file) => {
    clearResult();
    setCurrent(file);
  };

  const submit = async (e) => {
    e.preventDefault();
    if (!current) return;
    setBusy(true);
    clearResult();
    const form = new FormData();
    form.append('file', current);
    form.append('remote_ok', accepted);
    if (prior) form.append('prior', prior);
    if (indication.trim()) form.append('indication', indication.trim());
    if (prior && priorReport.trim()) form.append('prior_report', priorReport.trim());
    try {
      const res = await apiFetch('/api/draft', { method: 'POST', body: form });
      if (!res.ok) return setError(`${t.draft_error}: ${await errorText(res, t)}`);
      const body = await res.json();
      setResult(body);
      setStatus(body);
      const top = Object.entries(body.classifier.raw).sort((a, b) => b[1] - a[1])[0];
      setCamTarget(top ? top[0] : '');
      if (body.report) {
        setEditedText(draftText(body.report));
      }
    } catch {
      setError(`${t.draft_error}: ${t.err_network}`);
    } finally {
      setBusy(false);
    }
  };

  const showGradcam = async (disease) => {
    const request = ++camRequest.current;
    setCamTarget(disease);
    setError('');
    setCamUrl(null);
    setCamBusy(!!disease);
    if (!disease) return;
    const form = new FormData();
    form.append('file', current);
    form.append('disease', disease);
    let image = null;
    let problem = '';
    try {
      const res = await apiFetch('/gradcam', { method: 'POST', body: form });
      if (res.ok) image = await res.blob();
      else problem = await errorText(res, t);
    } catch {
      problem = t.err_network;
    }
    if (request !== camRequest.current) return;
    setCamBusy(false);
    if (image) setCamUrl(URL.createObjectURL(image));
    else setError(`Grad-CAM: ${problem}`);
  };

  const copyDraft = async () => {
    try {
      await navigator.clipboard.writeText(editedText); // missing when the page is not served over https or localhost
      setCopied(t.draft_copied);
    } catch {
      setCopied(t.draft_copy_failed);
    }
  };

  const sentenceKey = (section, i) => `${section}-${i}`;
  const boxActive = (box, i) =>
    (active?.kind === 'box' && active.key === i) ||
    (active?.kind === 'sentence' && linked(active.text, box));
  const sentenceActive = (section, i, text) =>
    (active?.kind === 'sentence' && active.key === sentenceKey(section, i)) ||
    (active?.kind === 'box' && linked(text, boxes[active.key]));

  const rawSorted = result ? Object.entries(result.classifier.raw).sort((a, b) => b[1] - a[1]) : [];

  return (
    <div className="flex-1 flex flex-col gap-5">
      {/* Fixed draft banner: stays visible while scrolling */}
      <div className="sticky top-20 z-40 rounded-2xl bg-amber-100 border border-amber-300 text-amber-900 px-4 py-3 flex items-center gap-3 shadow-sm">
        <span aria-hidden="true" className="material-symbols-outlined">warning</span>
        <div className="flex flex-col">
          <span className="text-sm font-bold">{t.draft_banner}</span>
          <span className="text-[11px]">{t.rv_no_tb}</span>
          {lang === 'en' && status?.notice && <span className="text-[11px]">{status.notice}</span>}
        </div>
      </div>

      <h1 className="font-geist text-2xl font-bold text-on-surface">{t.draft_title}</h1>

      {status && !status.vlm_available && (
        <div className="rounded-2xl bg-surface-container-low border border-outline-variant/30 px-4 py-3 text-xs text-on-surface-variant">
          <b>{t.draft_vlm_off}</b> {status.vlm_reason}
        </div>
      )}

      {needsConsent && <RemoteConsent lang={lang} onAccept={() => setAccepted(true)} />}

      <form onSubmit={submit} className="bg-surface-container-lowest rounded-3xl p-5 border border-outline-variant/20 shadow-sm grid grid-cols-1 lg:grid-cols-2 gap-4">
        <FileField t={t} label={t.draft_current} onChange={changeCurrent} disabled={busy} required />
        <FileField t={t} label={t.draft_prior} onChange={setPrior} disabled={busy} />
        <label className="flex flex-col gap-1.5 text-xs font-semibold text-on-surface-variant">
          {t.draft_indication}
          <input
            value={indication}
            onChange={(e) => setIndication(e.target.value)}
            className="rounded-xl border border-outline-variant/40 px-3 py-2 text-sm font-normal text-on-surface"
          />
        </label>
        {prior && (
          <label className="flex flex-col gap-1.5 text-xs font-semibold text-on-surface-variant">
            {t.draft_prior_report}
            <textarea
              rows={3}
              value={priorReport}
              onChange={(e) => setPriorReport(e.target.value)}
              className="rounded-xl border border-outline-variant/40 px-3 py-2 text-sm font-normal text-on-surface"
            />
          </label>
        )}
        <div className="lg:col-span-2 flex items-center gap-3">
          <button
            type="submit"
            disabled={!current || busy || needsConsent}
            className="px-5 py-2.5 rounded-xl bg-primary text-white text-sm font-semibold disabled:opacity-50 flex items-center gap-2"
          >
            {busy && <span className="w-4 h-4 border-2 border-white/40 border-t-white rounded-full animate-spin" />}
            {busy ? t.draft_generating : t.draft_generate}
          </button>
          {error && <span role="alert" className="text-xs text-red-600">{error}</span>}
        </div>
      </form>

      {result && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
          {/* Image with boxes, or the Grad-CAM overlay */}
          <div className="bg-surface-container-lowest rounded-3xl p-5 border border-outline-variant/20 shadow-sm flex flex-col gap-3">
            <div className="flex items-center gap-3 text-xs">
              <span className="font-semibold text-on-surface-variant">{t.draft_gradcam}</span>
              <select
                aria-label={t.draft_gradcam}
                value={camUrl || camBusy ? camTarget : ''}
                onChange={(e) => showGradcam(e.target.value)}
                className="rounded-xl border border-outline-variant/40 px-2 py-1.5"
              >
                <option value="">{t.draft_view_xray}</option>
                {rawSorted.map(([name, score]) => (
                  <option key={name} value={name}>{getPathologyTranslation(name, lang)} ({score.toFixed(2)})</option>
                ))}
              </select>
              {camBusy && <span className="w-4 h-4 border-2 border-primary/30 border-t-primary rounded-full animate-spin" />}
            </div>
            <div className="relative w-full bg-black rounded-2xl overflow-hidden">
              {noPreview && !camUrl ? (
                <p className="p-8 text-center text-xs text-white/80">{t.draft_no_preview}</p>
              ) : (camUrl || imageUrl) && (
                <img src={camUrl || imageUrl} alt={camUrl ? `Grad-CAM: ${camTarget}` : t.draft_view_xray}
                  onError={() => !camUrl && setNoPreview(true)} className="w-full h-auto block" />
              )}
              {!camUrl && boxes.length > 0 && (
                <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" className="absolute inset-0 w-full h-full">
                  {boxes.map((box, i) => {
                    const [y0, x0, y1, x1] = box.box_2d;
                    const on = boxActive(box, i);
                    return (
                      <g key={i} className="cursor-pointer" onClick={() => setActive(on ? null : { kind: 'box', key: i })}>
                        <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill={on ? 'rgba(250,204,21,0.25)' : 'none'}
                          stroke={on ? '#facc15' : '#2dd4bf'} strokeWidth={on ? 6 : 3} />
                        <text x={x0 + 6} y={y0 + 28} fill={on ? '#facc15' : '#2dd4bf'} fontSize="26" fontWeight="600">{box.label}</text>
                      </g>
                    );
                  })}
                </svg>
              )}
            </div>
          </div>

          <div className="flex flex-col gap-5">
            {/* Draft report: click a sentence to highlight its box */}
            {report && (
              <div className="bg-surface-container-lowest rounded-3xl p-5 border border-outline-variant/20 shadow-sm flex flex-col gap-3">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] text-on-surface-variant">{boxes.length > 0 && t.draft_hint_click}</span>
                  <div className="flex gap-2">
                    <button onClick={() => setEditing(!editing)} className="px-3 py-1.5 rounded-xl bg-primary/10 text-primary text-xs font-semibold">
                      {editing ? t.draft_done : t.draft_edit}
                    </button>
                    <button onClick={copyDraft} className="px-3 py-1.5 rounded-xl bg-primary/10 text-primary text-xs font-semibold">
                      {copied || t.draft_copy}
                    </button>
                  </div>
                </div>
                {editing ? (
                  <textarea rows={10} value={editedText} onChange={(e) => { setEditedText(e.target.value); setCopied(''); }}
                    className="rounded-xl border border-outline-variant/40 p-3 text-sm font-mono" />
                ) : editedText !== draftText(report) ? (
                  <div className="flex flex-col gap-1">
                    <span className="text-xs font-bold uppercase text-primary">{t.draft_edited}</span>
                    <p className="text-sm leading-relaxed text-on-surface whitespace-pre-wrap">{editedText}</p>
                  </div>
                ) : (
                  sections.map((section) => (
                    <div key={section.key} className="flex flex-col gap-1">
                      <span className="text-xs font-bold uppercase text-primary">{section.title}</span>
                      <p className="text-sm leading-relaxed text-on-surface">
                        {section.sentences.length === 0 && <span className="text-on-surface-variant">-</span>}
                        {section.sentences.map((s, i) => {
                          const key = sentenceKey(section.key, i);
                          const on = sentenceActive(section.key, i, s);
                          return (
                            <span key={key}
                              onClick={() => setActive(active?.key === key ? null : { kind: 'sentence', key, text: s })}
                              className={`cursor-pointer rounded px-0.5 ${on ? 'bg-yellow-200' : 'hover:bg-surface-container-high'}`}>
                              {s}{' '}
                            </span>
                          );
                        })}
                      </p>
                    </div>
                  ))
                )}
              </div>
            )}

            {/* Consistency flags: only when they are switched on (flags_enabled) */}
            {result.flags !== null && <div className="bg-surface-container-lowest rounded-3xl p-5 border border-outline-variant/20 shadow-sm flex flex-col gap-2">
              <span className="text-xs font-bold uppercase text-primary">{t.draft_flags}</span>
              {result.flags.length === 0 ? (
                <span className="text-xs text-emerald-700">{t.draft_no_flags}</span>
              ) : (
                result.flags.map((f) => (
                  <div key={f.label} className="flex gap-2 items-start text-xs rounded-xl bg-amber-50 border border-amber-200 px-3 py-2">
                    <span aria-hidden="true" className="material-symbols-outlined text-amber-600 text-[18px]">flag</span>
                    <span>{f.reason}</span>
                  </div>
                ))
              )}
            </div>}

            {/* Classifier scores on the shared labels, with their thresholds: the highest first, the others on request */}
            <div className="bg-surface-container-lowest rounded-3xl p-5 border border-outline-variant/20 shadow-sm flex flex-col gap-2">
              <span className="text-xs font-bold uppercase text-primary">{t.draft_scores}</span>
              {Object.entries(result.classifier.scores).sort((a, b) => b[1] - a[1]).slice(0, allScores ? undefined : 1).map(([label, score]) => {
                const thr = result.classifier.thresholds[label];
                return (
                  <div key={label} className="flex items-center gap-3 text-xs">
                    <span className="w-28 sm:w-48 truncate" title={label}>{getPathologyTranslation(label, lang)}</span>
                    <div className="relative flex-1 h-2 rounded-full bg-surface-container-high">
                      <div className={`h-2 rounded-full ${score >= thr ? 'bg-amber-500' : 'bg-teal-500'}`} style={{ width: `${score * 100}%` }} />
                      <div className="absolute -top-1 w-0.5 h-4 bg-on-surface" style={{ left: `${thr * 100}%` }} title={`${t.draft_threshold} ${thr.toFixed(2)}`} />
                    </div>
                    <span className="w-10 text-right tabular-nums">{score.toFixed(2)}</span>
                  </div>
                );
              })}
              <button type="button" onClick={() => setAllScores(!allScores)} aria-expanded={allScores} className="self-start text-xs text-primary underline cursor-pointer">
                {allScores ? t.scores_less : t.scores_all}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
