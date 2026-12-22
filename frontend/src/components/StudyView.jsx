import React, { useCallback, useEffect, useRef, useState } from 'react';
import { translations } from '../i18n';
import { apiFetch, errorText } from '../api';
import { modalityName, presetName, studyDate } from '../studies';
import StudyChat from './StudyChat';

// A CT or MRI study (experimental): a slice viewer with the study chat beside it.
// Slices are PNGs from GET /api/studies/{id}/slices/{i}?preset=..., fetched with the login token as blobs.
// The slice on screen is fetched first, then its neighbours, so scrolling stays smooth.

const AHEAD = 6; // neighbours fetched on each side of the slice on screen
const PARALLEL = 4; // slice requests at the same time
const KEEP = 240; // blob URLs kept; the ones farthest from the slice on screen are dropped first
const WHEEL_STEP = 60; // wheel distance (pixels) per slice for trackpads; a mouse wheel notch is one slice
const DRAG_STEP = 8; // pixels of vertical drag per slice

// Cached slice images for one study and preset. Returns the URL to show for `index` (the nearest one already
// loaded while it is fetched, so the picture never goes blank), whether it is still loading, and any error.
function useSlices(studyId, nSlices, preset, index) {
  const cache = useRef(new Map()); // key -> blob URL
  const failed = useRef(new Set());
  const inflight = useRef(new Set());
  const queue = useRef([]);
  const wanted = useRef(index);
  const [, setVersion] = useState(0); // re-render when a slice arrives
  const [retry, setRetry] = useState(0);
  const key = (i) => `${preset}/${i}`;

  // Drop everything when another study is shown; free the blob URLs on the way out
  useEffect(() => {
    const urls = cache.current;
    return () => {
      urls.forEach((url) => URL.revokeObjectURL(url));
      urls.clear();
    };
  }, [studyId]);

  const pump = useCallback(() => {
    while (inflight.current.size < PARALLEL && queue.current.length) {
      const i = queue.current.shift();
      const k = `${preset}/${i}`;
      if (cache.current.has(k) || inflight.current.has(k) || failed.current.has(k)) continue;
      inflight.current.add(k);
      apiFetch(`/api/studies/${encodeURIComponent(studyId)}/slices/${i}?preset=${encodeURIComponent(preset)}`)
        .then((res) => (res.ok ? res.blob() : Promise.reject(new Error(res.statusText))))
        .then((blob) => {
          cache.current.set(k, URL.createObjectURL(blob));
          if (cache.current.size > KEEP) {
            // Forget the slices farthest from the one on screen
            const far = [...cache.current.keys()]
              .map((name) => [name, Math.abs(Number(name.split('/')[1]) - wanted.current)])
              .sort((a, b) => b[1] - a[1])
              .slice(0, cache.current.size - KEEP);
            far.forEach(([name]) => {
              URL.revokeObjectURL(cache.current.get(name));
              cache.current.delete(name);
            });
          }
        })
        .catch(() => failed.current.add(k))
        .finally(() => {
          inflight.current.delete(k);
          setVersion((v) => v + 1);
          pump();
        });
    }
  }, [studyId, preset]);

  // The slice on screen first, then the nearest neighbours, a little further in the direction of travel
  useEffect(() => {
    const previous = wanted.current;
    wanted.current = index;
    const forward = index >= previous ? 1 : -1;
    const order = [index];
    for (let d = 1; d <= AHEAD; d += 1) order.push(index + forward * d, index - forward * d);
    for (let d = AHEAD + 1; d <= AHEAD + 4; d += 1) order.push(index + forward * d);
    queue.current = order.filter((i) => i >= 0 && i < nSlices);
    pump();
  }, [index, nSlices, pump, retry]);

  let shown = cache.current.get(key(index));
  if (!shown) {
    // Nearest loaded slice of this preset meanwhile
    for (let d = 1; d < nSlices && !shown; d += 1) shown = cache.current.get(key(index - d)) || cache.current.get(key(index + d));
  }
  const error = failed.current.has(key(index));
  return {
    url: shown,
    exact: cache.current.has(key(index)),
    error,
    retry: () => {
      failed.current.delete(key(index));
      setRetry((r) => r + 1);
    },
  };
}

const FINDINGS_POLL_MS = 4000; // the detector takes minutes on a CPU; a poll is a small JSON read

// Detector candidates for the study (GET /api/studies/{id}/findings), polled while the detector runs. Stops on a
// final status, on an error answer and when the view closes. null until the first answer.
function useFindings(studyId) {
  const [findings, setFindings] = useState(null);
  useEffect(() => {
    let stopped = false;
    let timer = null;
    setFindings(null);
    const poll = () => apiFetch(`/api/studies/${encodeURIComponent(studyId)}/findings`)
      .then((res) => (res.ok ? res.json() : { status: 'unavailable', items: [] }))
      .catch(() => ({ status: 'retry', items: [] })) // the network went away: ask again later
      .then((data) => {
        if (stopped) return;
        if (data.status !== 'retry') setFindings(data);
        if (data.status === 'pending' || data.status === 'retry') timer = setTimeout(poll, FINDINGS_POLL_MS);
      });
    poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [studyId]);
  return findings;
}

// Boxes of the detector's items that reach the slice on screen, drawn over the image. The SVG has the slice's own
// pixel grid as its viewBox and "meet" scaling, which places it exactly like the image's object-contain.
function FindingBoxes({ items, index, natural, spacing, label }) {
  if (!natural || !items.length) return null;
  const [, dy, dx] = spacing.length === 3 ? spacing : [1, 1, 1];
  const here = items.filter((it) => it.slices?.[0] <= index && index <= it.slices?.[1]);
  if (!here.length) return null;
  return (
    <svg
      aria-label={label}
      role="img"
      viewBox={`0 0 ${natural.w} ${natural.h}`}
      preserveAspectRatio="xMidYMid meet"
      className="absolute inset-0 w-full h-full pointer-events-none"
    >
      {here.map((it) => {
        // center is in voxels (z, y, x); voxel i covers pixels i..i+1, so its centre is at i + 0.5
        // a tumour is not round: it comes with its own box [y0, x0, y1, x1]
        const w = it.box ? it.box[3] - it.box[1] : it.size_mm / dx;
        const h = it.box ? it.box[2] - it.box[0] : it.size_mm / dy;
        const cx = it.box ? (it.box[1] + it.box[3]) / 2 : it.center[2] + 0.5;
        const cy = it.box ? (it.box[0] + it.box[2]) / 2 : it.center[1] + 0.5;
        const pad = Math.max(2, 0.15 * Math.max(w, h)); // a margin so the box does not hide the edge it marks
        const central = index === it.slice;
        return (
          <rect
            key={`${it.slice}-${it.center.join(',')}`}
            x={cx - w / 2 - pad}
            y={cy - h / 2 - pad}
            width={w + 2 * pad}
            height={h + 2 * pad}
            fill="none"
            stroke="#fbbf24"
            strokeWidth={Math.max(1, natural.w / 300)}
            strokeDasharray={central ? undefined : `${natural.w / 80} ${natural.w / 120}`}
            vectorEffect="non-scaling-stroke"
          />
        );
      })}
    </svg>
  );
}

function Info({ label, children, mono }) {
  return (
    <div className="min-w-0">
      <div className="text-[11px] text-on-surface-variant font-medium">{label}</div>
      <div className={`font-bold text-sm text-on-surface break-words ${mono ? 'font-mono text-xs leading-5' : ''}`}>{children || '—'}</div>
    </div>
  );
}

export default function StudyView({ study, onBack, lang = 'uz' }) {
  const t = translations[lang] || translations.uz;
  const sv = (value) => t.server_values[value] || value;
  const n = Math.max(1, study.n_slices || 1);
  const presets = study.presets?.length ? study.presets : ['auto'];
  const [index, setIndex] = useState(Math.floor((n - 1) / 2)); // the middle of the study shows the most
  const [preset, setPreset] = useState(presets[0]);
  const [seen, setSeen] = useState([]); // slices the model saw for the latest answer
  const [patient, setPatient] = useState(null);
  const [chatStatus, setChatStatus] = useState(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState('');
  const viewer = useRef(null);
  const slices = useSlices(study.study_id, n, preset, index);
  const findings = useFindings(study.study_id);
  const [natural, setNatural] = useState(null); // the slice image's own pixel size, for the detector boxes
  const findItems = findings?.status === 'done' ? findings.items || [] : [];

  const go = useCallback((i) => setIndex(Math.min(n - 1, Math.max(0, Math.round(i)))), [n]);
  const step = useCallback((d) => setIndex((i) => Math.min(n - 1, Math.max(0, i + d))), [n]);

  // The patient, for the header and for "back"
  useEffect(() => {
    let stale = false;
    apiFetch(`/api/patient/${encodeURIComponent(study.patient_id)}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => { if (!stale) setPatient(data); })
      .catch(() => {});
    return () => { stale = true; };
  }, [study.patient_id]);

  // Asked again after an error and on request: the model server can go away or come back.
  const loadChatStatus = useCallback(() => apiFetch('/api/study-chat/status')
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))
    .catch((err) => ({ available: false, reason: err.message, question_groups: [], questions: [] }))
    .then(setChatStatus), []);
  useEffect(() => { loadChatStatus(); }, [loadChatStatus]);

  // Mouse wheel over the image changes the slice, not the page (so the listener may not be passive)
  useEffect(() => {
    const el = viewer.current;
    if (!el) return undefined;
    let travel = 0;
    const onWheel = (e) => {
      e.preventDefault();
      if (e.deltaMode !== 0 || Math.abs(e.deltaY) >= WHEEL_STEP) {
        travel = 0;
        step(Math.sign(e.deltaY));
        return;
      }
      travel += e.deltaY; // a trackpad sends many small steps
      if (Math.abs(travel) >= WHEEL_STEP) {
        step(Math.sign(travel));
        travel = 0;
      }
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [step]);

  // Arrow keys anywhere on the page, except while typing or on the slider (it moves itself)
  useEffect(() => {
    const onKey = (e) => {
      const tag = e.target.tagName;
      if (confirmDelete || e.altKey || e.ctrlKey || e.metaKey || ['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)
        || e.target.isContentEditable) return;
      const moves = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1, PageUp: -10, PageDown: 10 };
      if (e.key in moves) step(moves[e.key]);
      else if (e.key === 'Home') go(0);
      else if (e.key === 'End') go(n - 1);
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [step, go, n, confirmDelete]);

  // Dragging up or down on the image also scrolls (touch screens have no wheel)
  const drag = useRef(null);
  const onPointerDown = (e) => {
    drag.current = { y: e.clientY, index };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e) => {
    if (!drag.current) return;
    go(drag.current.index + (e.clientY - drag.current.y) / DRAG_STEP);
  };
  const onPointerUp = () => { drag.current = null; };

  const deleteStudy = async () => {
    setDeleting(true);
    setDeleteError('');
    try {
      const res = await apiFetch(`/api/studies/${encodeURIComponent(study.study_id)}`, { method: 'DELETE' });
      if (!res.ok) throw new Error(await errorText(res, t));
      onBack(patient);
    } catch (err) {
      setDeleteError(`${t.vol_delete_error} ${err.message || ''}`.trim());
      setDeleting(false);
    }
  };

  const spacing = Array.isArray(study.spacing) ? study.spacing : [];
  const mm = (v) => (typeof v === 'number' ? (v >= 10 ? v.toFixed(0) : v.toFixed(2).replace(/\.?0+$/, '')) : '?');
  const position = typeof spacing[0] === 'number' ? `${(index * spacing[0]).toFixed(1)} mm` : null;
  const seenSet = new Set(seen);
  const frac = (i) => (n > 1 ? i / (n - 1) : 0.5);

  return (
    <div className="flex-1 flex flex-col gap-6">
      {/* Patient and study header */}
      <div className="bg-surface-container-lowest rounded-3xl p-6 shadow-sm border border-outline-variant/20 flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
        <div className="flex items-center gap-4 min-w-0">
          <button
            type="button"
            onClick={() => onBack(patient)}
            aria-label={patient ? t.vol_back : t.vol_back_dashboard}
            title={patient ? t.vol_back : t.vol_back_dashboard}
            className="h-12 w-12 shrink-0 rounded-full bg-primary/10 hover:bg-primary/20 flex items-center justify-center text-primary cursor-pointer"
          >
            <span aria-hidden="true" className="material-symbols-outlined text-[26px]">arrow_back</span>
          </button>
          <div className="flex flex-col min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="font-geist text-xl font-bold text-on-surface break-words min-w-0">{patient?.name || study.patient_id}</h2>
              <span className="text-xs font-bold px-2.5 py-0.5 bg-primary text-white rounded-full whitespace-nowrap">
                {modalityName(study.modality, t)}
              </span>
              <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-900 border border-amber-300 whitespace-nowrap">
                {t.vol_exp_tag}
              </span>
            </div>
            <p className="text-[11px] text-on-surface-variant font-bold uppercase tracking-wider mt-1">
              ID: {study.patient_id}
              {patient && <> • {t.pt_years(patient.age)} • {sv(patient.gender)}</>}
              {' '}• {studyDate(study.created_at)}
            </p>
          </div>
        </div>
        <div className="text-xs font-semibold text-on-surface-variant md:text-right break-words max-w-md">
          {study.description || study.body_part}
        </div>
      </div>

      {/* Persistent: CT/MRI is not validated in this app */}
      <div role="note" className="bg-amber-50 border-2 border-amber-400 text-amber-900 rounded-3xl px-5 py-4 flex items-start gap-3">
        <span aria-hidden="true" className="material-symbols-outlined text-amber-600 text-[28px]">science</span>
        <div>
          <p className="font-geist font-bold text-sm uppercase tracking-wide">{t.vol_experimental}</p>
          <p className="text-xs mt-0.5 leading-relaxed">{t.vol_experimental_text}</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 flex-1">
        <div className="lg:col-span-8 flex flex-col gap-6">
          {/* Slice viewer */}
          <div
            ref={viewer}
            role="group"
            aria-roledescription="slice viewer"
            aria-label={`${modalityName(study.modality, t)}: ${t.vol_slice_of(index + 1, n)}`}
            className="bg-black rounded-3xl overflow-hidden relative shadow-xl border border-surface-container-high h-[620px] select-none touch-none"
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
          >
            {/* The image keeps clear of the controls below it */}
            <div className="absolute inset-x-0 top-0 bottom-[118px] flex items-center justify-center">
              {slices.url ? (
                <img
                  src={slices.url}
                  alt={`${modalityName(study.modality, t)} ${t.vol_slice_of(index + 1, n)}`}
                  draggable={false}
                  onLoad={(e) => {
                    const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
                    if (w && h && (natural?.w !== w || natural?.h !== h)) setNatural({ w, h });
                  }}
                  className="w-full h-full object-contain pointer-events-none"
                />
              ) : !slices.error && (
                <span role="status" aria-label={t.vol_loading} className="w-10 h-10 border-4 border-white/20 border-t-white rounded-full animate-spin" />
              )}

              {slices.url && (
                <FindingBoxes items={findItems} index={index} natural={natural} spacing={spacing} label={t.vol_find_box} />
              )}

              {slices.error && (
                <div role="alert" onPointerDown={(e) => e.stopPropagation()} className="absolute z-20 flex flex-col items-center gap-2 bg-black/75 rounded-2xl px-4 py-3 text-white text-xs font-semibold">
                  {t.vol_slice_error}
                  <button type="button" onClick={slices.retry} className="px-3 py-1 rounded-full bg-white text-black font-bold cursor-pointer">
                    {t.vol_retry}
                  </button>
                </div>
              )}
            </div>

            {/* Always on the image: what this is, and that it is not validated */}
            <div className="absolute top-4 left-4 z-20 flex flex-col gap-1.5 items-start pointer-events-none">
              <span className="px-2.5 py-1 rounded-full bg-amber-400 text-amber-950 text-[11px] font-bold shadow">{t.vol_experimental}</span>
            </div>
            <div className="absolute top-4 right-4 z-20 bg-black/60 text-white rounded-xl px-3 py-1.5 text-[11px] font-bold font-mono pointer-events-none text-right">
              <div>{modalityName(study.modality, t)} {study.body_part}</div>
              <div className="text-white/70">{presetName(preset, t)}</div>
            </div>
            <div className="absolute top-16 left-4 z-20 bg-black/60 text-white rounded-xl px-3 py-1.5 font-mono pointer-events-none" aria-live="polite">
              <div className="text-sm font-bold flex items-center gap-2">
                {t.vol_slice_of(index + 1, n)}
                {!slices.exact && !slices.error && <span className="w-3 h-3 border-2 border-white/30 border-t-white rounded-full animate-spin" />}
              </div>
              {position && <div className="text-[10px] text-white/70">z {position}</div>}
              {seenSet.has(index) && <div className="text-[10px] font-bold text-amber-300">{t.vol_model_saw}</div>}
            </div>

            {/* Controls */}
            <div
              className="absolute bottom-4 left-4 right-4 z-30 flex flex-col gap-3 bg-surface/90 backdrop-blur-md rounded-2xl p-3.5 shadow-lg border border-outline-variant/30"
              onPointerDown={(e) => e.stopPropagation()}
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[11px] font-bold text-on-surface uppercase tracking-wide mr-1">{t.vol_presets_label}</span>
                {presets.map((p) => (
                  <button
                    key={p}
                    type="button"
                    aria-pressed={preset === p}
                    onClick={() => setPreset(p)}
                    className={`px-3 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
                      preset === p ? 'bg-primary text-white shadow-sm' : 'bg-surface border border-outline-variant text-on-surface hover:bg-surface-container'
                    }`}
                  >
                    {presetName(p, t)}
                  </button>
                ))}
                <div className="ml-auto flex items-center gap-1">
                  <button type="button" onClick={() => step(-1)} disabled={index === 0} aria-label={`${t.vol_slider} -1`} className="w-8 h-8 rounded-full bg-surface border border-outline-variant flex items-center justify-center disabled:opacity-40 cursor-pointer">
                    <span aria-hidden="true" className="material-symbols-outlined text-[18px]">keyboard_arrow_up</span>
                  </button>
                  <button type="button" onClick={() => step(1)} disabled={index === n - 1} aria-label={`${t.vol_slider} +1`} className="w-8 h-8 rounded-full bg-surface border border-outline-variant flex items-center justify-center disabled:opacity-40 cursor-pointer">
                    <span aria-hidden="true" className="material-symbols-outlined text-[18px]">keyboard_arrow_down</span>
                  </button>
                </div>
              </div>
              <div className="relative">
                {/* Marks for the slices the model saw */}
                {seen.length > 0 && (
                  <div aria-hidden="true" className="absolute -top-2 left-0 right-0 h-2 pointer-events-none">
                    {seen.map((i) => (
                      <span
                        key={i}
                        className={`absolute top-0 w-0.5 h-2 rounded-full ${i === index ? 'bg-primary' : 'bg-amber-500'}`}
                        style={{ left: `calc(8px + (100% - 16px) * ${frac(i)})` }}
                      />
                    ))}
                  </div>
                )}
                <input
                  type="range"
                  min="0"
                  max={n - 1}
                  value={index}
                  onChange={(e) => go(Number(e.target.value))}
                  aria-label={t.vol_slider}
                  aria-valuetext={t.vol_slice_of(index + 1, n)}
                  className="w-full h-1.5 bg-outline-variant rounded-lg appearance-none cursor-pointer accent-primary"
                />
              </div>
            </div>
          </div>
          <p className="text-[11px] text-on-surface-variant -mt-4 px-2">{t.vol_keys_hint}</p>

          {/* Detector candidates: hidden when there is no detector for this study */}
          {findings && findings.status !== 'unavailable' && (
            <section aria-label={t.vol_find_title} className="bg-surface-container-lowest rounded-3xl p-5 shadow-sm border border-amber-300/60 flex flex-col gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span aria-hidden="true" className="material-symbols-outlined text-amber-600">radar</span>
                <h3 className="text-base font-bold text-on-surface">{t.vol_find_title}</h3>
                <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-900 border border-amber-300">
                  {t.vol_find_label}
                </span>
              </div>
              {findings.status === 'pending' && (
                <p role="status" className="text-xs text-on-surface-variant flex items-center gap-2">
                  <span className="w-3 h-3 border-2 border-outline-variant border-t-primary rounded-full animate-spin" />
                  {t.vol_find_pending}
                </p>
              )}
              {findings.status === 'error' && <p className="text-xs font-semibold text-error">{t.vol_find_error}</p>}
              {findings.status === 'done' && findItems.length === 0 && (
                <p className="text-xs text-on-surface-variant">{study.modality === 'MR' ? t.vol_find_none_mr : t.vol_find_none}</p>
              )}
              {findItems.length > 0 && (
                <ul className="flex flex-wrap gap-2">
                  {findItems.map((it) => {
                    const mm = Math.round(it.size_mm);
                    // a tumour's score is not a chance of being right, so its volume is shown instead
                    const label = it.kind === 'tumour'
                      ? t.vol_find_item_mr(it.slice + 1, mm, Math.round(it.volume_ml))
                      : t.vol_find_item(it.slice + 1, mm, Math.round(it.score * 100));
                    const on = it.slices[0] <= index && index <= it.slices[1];
                    return (
                      <li key={`${it.slice}-${it.center.join(',')}`}>
                        <button
                          type="button"
                          onClick={() => go(it.slice)}
                          title={t.vol_find_jump(it.slice + 1)}
                          aria-label={`${label}. ${t.vol_find_jump(it.slice + 1)}`}
                          aria-pressed={on}
                          className={`px-3 py-1.5 rounded-xl text-xs font-bold font-mono cursor-pointer border transition-all ${
                            on ? 'bg-amber-400 text-amber-950 border-amber-500' : 'bg-surface border-outline-variant text-on-surface hover:bg-surface-container'
                          }`}
                        >
                          {label}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
              {findings.model && <p className="text-[10px] text-on-surface-variant">{findings.model}. {findings.notice}</p>}
            </section>
          )}

          {/* Series information */}
          <div className="bg-surface-container-lowest rounded-3xl p-6 shadow-sm border border-outline-variant/20 flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-surface-container-high pb-4">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-full bg-secondary/15 flex items-center justify-center text-secondary">
                  <span aria-hidden="true" className="material-symbols-outlined">stacks</span>
                </div>
                <h3 className="text-base font-bold text-on-surface">{t.vol_series}</h3>
              </div>
              {confirmDelete ? (
                <div role="alertdialog" aria-label={t.vol_delete} className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-semibold text-error">{t.vol_delete_confirm}</span>
                  <button type="button" disabled={deleting} onClick={() => setConfirmDelete(false)} className="px-3 py-1.5 bg-surface-container-high rounded-xl font-bold cursor-pointer disabled:opacity-50">
                    {t.btn_cancel}
                  </button>
                  <button type="button" disabled={deleting} onClick={deleteStudy} className="px-3 py-1.5 bg-error text-white rounded-xl font-bold cursor-pointer disabled:opacity-50">
                    {t.vol_delete_yes}
                  </button>
                </div>
              ) : (
                <button type="button" onClick={() => { setDeleteError(''); setConfirmDelete(true); }} className="px-3 py-1.5 bg-error/10 text-error hover:bg-error/20 rounded-xl text-xs font-bold flex items-center gap-1.5 cursor-pointer">
                  <span aria-hidden="true" className="material-symbols-outlined text-base">delete</span>
                  {t.vol_delete}
                </button>
              )}
            </div>
            {deleteError && <p role="alert" className="text-xs font-semibold text-error bg-error/10 rounded-xl px-4 py-2">{deleteError}</p>}
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
              <Info label={t.vol_modality_label}>{modalityName(study.modality, t)}</Info>
              <Info label={t.vol_body_part}>{study.body_part}</Info>
              <Info label={t.vol_slices}>{n}</Info>
              <Info label={t.vol_description}>{study.description}</Info>
              <Info label={t.vol_spacing} mono>{spacing.length === 3 ? spacing.map(mm).join(' × ') : ''}</Info>
              <Info label={t.vol_uploaded}>{studyDate(study.created_at)}</Info>
              <div className="col-span-2 sm:col-span-3">
                <Info label={t.vol_study_id} mono>{study.study_id}</Info>
              </div>
            </div>
          </div>
        </div>

        {/* Study chat */}
        <div className="lg:col-span-4">
          <div className="bg-surface-container-lowest rounded-[2rem] shadow-lg flex flex-col border border-primary/10 h-[620px] overflow-hidden">
            <div className="p-3 bg-primary text-white flex flex-col gap-1 text-center">
              <span className="text-sm font-bold flex items-center justify-center gap-1.5">
                <span aria-hidden="true" className="material-symbols-outlined text-[18px]">smart_toy</span>
                {modalityName(study.modality, t)} MedGemma
              </span>
              <span className="text-[10px]">{t.schat_banner}</span>
            </div>
            <StudyChat
              key={study.study_id}
              study={study}
              status={chatStatus}
              onRefresh={loadChatStatus}
              onJump={go}
              onSlices={setSeen}
              current={index}
              lang={lang}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
