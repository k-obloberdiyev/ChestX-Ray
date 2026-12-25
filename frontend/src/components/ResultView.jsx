import React, { useState, useEffect, useRef } from 'react';
import { translations, getPathologyTranslation } from '../i18n';
import { apiFetch, errorText, openReport } from '../api';
import ChatPanel from './ChatPanel';
import { PatientStudies } from './StudyList';

const CORRECT_OPTIONS = [
  "Surunkali Obstruktiv O'pka Kasalligi (SOO'K / XOBL)",
  'Pneumonia', 'Pneumothorax', 'Atelectasis', 'Emphysema', 'Edema', 'Consolidation',
  'Infiltration', 'Effusion', 'Fibrosis', 'Cardiomegaly',
];

// A missing image is replaced by a message, never by a stock X-ray: that would present someone else's scan
// as this patient's. Use it with key={src}, so a failed image does not hide the next one.
export function ScanImage({ src, missing, ...img }) {
  const [failed, setFailed] = useState(!src);
  // Above the heatmap (z-20), which may still be there when the X-ray itself is gone
  if (failed) return missing ? <p role="status" className="relative z-[25] px-3 py-2 rounded-xl bg-black/70 text-xs font-semibold text-white">{missing}</p> : null;
  return <img src={src} onError={() => setFailed(true)} {...img} />;
}

// Did a doctor replace the AI's finding? A later approval overwrites the status, but only a correction ever sets
// rejection_reason (to "" when no reason was typed).
export const isCorrected = (scan) => !!scan.status?.includes('Rad') || scan.rejection_reason != null;

// The finding the stored heatmap belongs to: the model's strongest pathology. Not scan.diagnosis, because a
// doctor may have corrected that since.
const heatmapFinding = (scan) => {
  if (!isCorrected(scan) && scan.diagnosis_eng === 'Norma') return 'Norma';
  const pathologies = (scan.raw_scores || []).filter((p) => p.disease !== 'Norma');
  if (!pathologies.length) return scan.diagnosis_eng || scan.diagnosis;
  return pathologies.reduce((top, p) => (p.score > top.score ? p : top)).disease;
};

export default function ResultView({ patient, onApproveSuccess, onOpenStudy, lang = 'uz' }) {
  const t = translations[lang] || translations.uz;
  const scans = patient?.scans || [];

  // The server stores Uzbek values: show them in the interface language
  const sv = (value) => t.server_values[value] || value;
  const nameOf = (name) => sv(getPathologyTranslation(name, lang));
  const findingName = (scan) => (lang === 'uz' ? scan.diagnosis : nameOf(scan.diagnosis_eng || scan.diagnosis));
  // The score belongs to the AI suggestion, so it is not shown next to a diagnosis the doctor entered
  const findingWithScore = (scan) =>
    isCorrected(scan) ? findingName(scan) : `${findingName(scan)} (${scan.probability}%)`;

  // Scans arrive newest first (index 0 = latest). Open on the latest scan, or on the one picked in the archive.
  const startIndex = Math.max(0, scans.findIndex((s) => s.scan_id === patient?.open_scan_id));
  const [selectedScanIndex, setSelectedScanIndex] = useState(startIndex);
  const activeScan = scans[selectedScanIndex] || scans[0];

  // Comparison view mode state
  const [viewMode, setViewMode] = useState('single'); // 'single' | 'compare'
  const comparing = viewMode === 'compare' && scans.length >= 2;
  const [chosenCompareIndex, setCompareScanIndex] = useState(null);
  // A scan is never compared with itself: without another choice, take the previous scan (or the next newer one)
  const compareScanIndex = chosenCompareIndex !== null && chosenCompareIndex !== selectedScanIndex
    ? chosenCompareIndex
    : selectedScanIndex + 1 < scans.length ? selectedScanIndex + 1 : selectedScanIndex - 1;

  const [opacity, setOpacity] = useState(80);
  const [heatmapVisible, setHeatmapVisible] = useState(true);

  // Comparison HUD controls
  const [leftOpacity, setLeftOpacity] = useState(80);
  const [leftHeatmapVisible, setLeftHeatmapVisible] = useState(true);
  const [rightOpacity, setRightOpacity] = useState(80);
  const [rightHeatmapVisible, setRightHeatmapVisible] = useState(true);

  const [allScores, setAllScores] = useState(false);
  const [activeSegmentTab, setActiveSegmentTab] = useState('simple'); // 'simple' | 'raw_scores' | 'technical'
  // Each of these remembers its scan, so nothing from one scan can show up on another
  const [pickedHeatmap, setPickedHeatmap] = useState(null); // { scanId, disease, url }
  const [loadingHeatmap, setLoadingHeatmap] = useState(null); // { scanId, disease }
  const [notice, setNotice] = useState(null); // { scanId, ok, text, at: 'heatmap' | 'review' }
  const heatmapRequest = useRef(0);

  // Go back to the first scan when a different patient is opened (not after approving a scan)
  useEffect(() => {
    setSelectedScanIndex(startIndex);
    setCompareScanIndex(null);
  }, [patient?.id]);

  useEffect(() => () => {
    if (pickedHeatmap) URL.revokeObjectURL(pickedHeatmap.url);
  }, [pickedHeatmap]);

  const [showDisapproveModal, setShowDisapproveModal] = useState(false);
  const [correctDisease, setCorrectDisease] = useState('');
  const [customDiseaseInput, setCustomDiseaseInput] = useState('');
  const [rejectionReason, setRejectionReason] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);

  if (!patient) return null;

  if (!activeScan) {
    return (
      <div className="flex-1 flex flex-col gap-6">
      <div className="bg-surface-container-lowest rounded-3xl p-10 shadow-sm border border-outline-variant/20 flex flex-col items-center text-center gap-2">
        <span aria-hidden="true" className="material-symbols-outlined text-primary text-4xl">personal_injury</span>
        <h2 className="font-geist text-xl font-bold text-on-surface">{patient.name}</h2>
        <p className="text-xs text-on-surface-variant font-bold">
          ID: {patient.id} • {t.pt_years(patient.age)} • {sv(patient.gender)}
        </p>
        <p className="text-sm font-semibold text-on-surface mt-4">{t.pt_no_scans}</p>
        <p className="text-sm text-on-surface-variant max-w-md">{t.rv_upload_hint}</p>
      </div>
      {/* CT/MRI studies (experimental): nothing is shown while there are none or CT/MRI is off */}
      {onOpenStudy && <PatientStudies patientId={patient.id} onOpenStudy={onOpenStudy} lang={lang} />}
      </div>
    );
  }

  const scanId = activeScan.scan_id;
  const picked = pickedHeatmap?.scanId === scanId ? pickedHeatmap : null;
  const selectedDisease = picked ? picked.disease : heatmapFinding(activeScan);
  const activeHeatmapUrl = picked ? picked.url : activeScan.heatmap_image;
  const selectedDiseaseName = nameOf(selectedDisease);
  const loadingDisease = loadingHeatmap?.scanId === scanId ? loadingHeatmap.disease : null;
  const noticeAt = (place) => (notice?.scanId === scanId && notice.at === place ? notice : null);
  const heatmapNotice = noticeAt('heatmap');
  const reviewNotice = noticeAt('review');

  const handleSelectDisease = async (disease) => {
    const request = ++heatmapRequest.current;
    setNotice(null);
    setLoadingHeatmap({ scanId, disease });
    try {
      const res = await apiFetch(`/api/gradcam/${encodeURIComponent(patient.id)}/${encodeURIComponent(disease)}?scan_id=${encodeURIComponent(scanId)}`);
      if (!res.ok) throw new Error(res.statusText);
      const blob = await res.blob();
      if (request !== heatmapRequest.current) return; // another finding was picked meanwhile
      setPickedHeatmap({ scanId, disease, url: URL.createObjectURL(blob) });
      setHeatmapVisible(true);
    } catch (e) {
      console.error("Grad-CAM xaritasini olishda xatolik:", e);
      if (request === heatmapRequest.current) {
        setNotice({ scanId, ok: false, at: 'heatmap', text: t.rv_gradcam_error(nameOf(disease)) });
      }
    } finally {
      if (request === heatmapRequest.current) setLoadingHeatmap(null);
    }
  };

  // POST a review decision for the scan on screen. Returns true when the server saved it.
  const submitReview = async (action, body, okText, failText) => {
    setIsSubmitting(true);
    setNotice(null);
    try {
      const res = await apiFetch(`/api/${action}/${encodeURIComponent(patient.id)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scan_id: scanId, ...body }),
      });
      if (!res.ok) {
        setNotice({ scanId, ok: false, at: 'review', text: await errorText(res, t) });
        return false;
      }
      onApproveSuccess(await res.json());
      setNotice({ scanId, ok: true, at: 'review', text: okText });
      return true;
    } catch (e) {
      console.error("Shifokor qarorini saqlashda xatolik:", e);
      setNotice({ scanId, ok: false, at: 'review', text: failText });
      return false;
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleApprove = () => submitReview('approve', {}, t.rv_approve_ok, t.rv_approve_error);

  // Always start empty: a reading typed for one scan must not be saved on another
  const openDisapproveModal = () => {
    setCorrectDisease('');
    setCustomDiseaseInput('');
    setRejectionReason('');
    setNotice(null);
    setShowDisapproveModal(true);
  };

  const handleDisapproveSubmit = async (e) => {
    e.preventDefault();
    const finalDiagnosis = correctDisease === 'CUSTOM' ? customDiseaseInput.trim() : correctDisease;
    if (!finalDiagnosis) return;
    const saved = await submitReview(
      'disapprove',
      {
        // The server stores the Uzbek name, and plain "Norma" for a normal scan
        correct_diagnosis: finalDiagnosis === 'Norma' ? 'Norma' : getPathologyTranslation(finalDiagnosis, 'uz'),
        rejection_reason: rejectionReason.trim(),
      },
      t.rv_reject_ok(nameOf(finalDiagnosis)),
      t.rv_reject_error,
    );
    if (saved) setShowDisapproveModal(false);
  };

  const isApproved = activeScan.status === 'Tasdiqlangan';
  const corrected = isCorrected(activeScan);
  const isPending = !isApproved && !corrected;
  // diagnosis_eng is "Norma" for normal scans (also after a doctor corrects a scan to normal)
  const isNormal = (activeScan.diagnosis_eng || activeScan.diagnosis) === 'Norma';
  const urgencyCode = activeScan.urgency?.urgency_code;
  const isUrgent = !isNormal && (urgencyCode === 'CRITICAL' || urgencyCode === 'HIGH');
  const riskClass = isNormal
    ? 'bg-success/10 border-success/30 text-success'
    : 'bg-error/10 border-error/30 text-error';

  const rawScores = activeScan.raw_scores || [];
  // One score at first: the finding the page names, plus the one on the heatmap if the doctor picked another
  const mainScore = rawScores.find((p) => p.disease === activeScan.diagnosis_eng)
    || rawScores.reduce((top, p) => (!top || p.score > top.score ? p : top), null);
  const shownScores = allScores ? rawScores : rawScores.filter((p) => p === mainScore || p.disease === picked?.disease);
  const findings = activeScan.findings || {};

  // Comparison: whichever two scans are chosen, the older one is "past" (left) and the newer one "current" (right).
  // Scans are newest first, so a higher index is older.
  const compareScan = scans[compareScanIndex] || activeScan;
  const [currentScan, pastScan] = selectedScanIndex <= compareScanIndex
    ? [activeScan, compareScan]
    : [compareScan, activeScan];

  return (
    <div className="flex-1 flex flex-col gap-6">
      
      {/* 1. Dynamic Status & Demographic Banner */}
      <div className={`bg-surface-container-lowest rounded-3xl p-6 shadow-sm border border-outline-variant/20 flex flex-col md:flex-row justify-between items-start md:items-center gap-4 relative overflow-hidden ${isApproved ? 'pt-12' : ''}`}>
        {isApproved && (
          <div className="absolute top-0 left-0 right-0 py-1.5 px-6 bg-success/15 border-b border-success/30 flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-success"></span>
            <span className="text-[10px] font-bold text-success uppercase tracking-wider">
              {t.rv_approved_by}: {[activeScan.approved_by, activeScan.approved_time].filter(Boolean).join(', ')}
            </span>
          </div>
        )}
        
        <div className="flex items-center gap-4 min-w-0">
          <div className="h-12 w-12 shrink-0 rounded-full bg-primary/10 flex items-center justify-center">
            <span aria-hidden="true" className="material-symbols-outlined text-primary text-[28px] font-light">personal_injury</span>
          </div>
          <div className="flex flex-col min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="font-geist text-xl font-bold text-on-surface break-words min-w-0">{patient.name}</h2>
              <span className="text-xs font-bold px-2.5 py-0.5 bg-surface-container rounded-full text-primary font-mono whitespace-nowrap">
                {t.pt_scans(scans.length)}
              </span>
            </div>
            <p className="text-[11px] text-on-surface-variant font-bold uppercase tracking-wider mt-1">
              ID: {patient.id} • {t.pt_years(patient.age)} • {sv(patient.gender)}
            </p>
          </div>
        </div>
        
        <div className="flex flex-wrap items-center gap-3 md:justify-end whitespace-nowrap">
          {/* View Mode Selector Tabs */}
          <div className="flex flex-wrap bg-surface-container-low p-1 rounded-2xl border border-outline-variant/40">
            <button
              onClick={() => setViewMode('single')}
              className={`px-4 py-2 rounded-xl text-xs font-bold transition-all cursor-pointer flex items-center gap-1.5 ${
                viewMode === 'single'
                  ? 'bg-white text-primary shadow-sm font-bold'
                  : 'text-on-surface-variant hover:text-on-surface'
              }`}
            >
              <span aria-hidden="true" className="material-symbols-outlined text-[16px]">visibility</span> {t.rv_single_view}
            </button>
            {scans.length >= 2 && (
              <button
                onClick={() => setViewMode('compare')}
                className={`px-4 py-2 rounded-xl text-xs font-bold transition-all cursor-pointer flex items-center gap-1.5 ${
                  viewMode === 'compare'
                    ? 'bg-white text-primary shadow-sm font-bold'
                    : 'text-on-surface-variant hover:text-on-surface'
                }`}
              >
                <span aria-hidden="true" className="material-symbols-outlined text-[16px]">compare</span> {t.rv_compare} ({scans.length})
              </button>
            )}
          </div>

          <div className={`px-4 py-2 rounded-full border ${riskClass}`}>
            <span className="text-xs font-bold flex items-center gap-2">
              <span className={`w-2 h-2 rounded-full ${isNormal ? 'bg-success' : 'bg-error animate-pulse'}`}></span>
              <span>{findingWithScore(activeScan)}</span>
            </span>
          </div>
        </div>
      </div>

      {/* AI review-priority banner. Red only for HIGH/CRITICAL priority; MODERATE findings are amber. */}
      {corrected ? (
        <div className="bg-surface-container-lowest p-5 rounded-3xl border-2 border-primary/30 shadow-sm flex items-start gap-3.5">
          <span aria-hidden="true" className="material-symbols-outlined text-primary text-[28px]">edit_note</span>
          <div className="min-w-0">
            <span className="bg-primary text-white text-[11px] font-bold px-2.5 py-0.5 rounded-full uppercase tracking-wider">
              {t.rv_corrected}
            </span>
            <h3 className="font-geist text-base font-bold text-on-surface mt-1 break-words">
              {t.rv_corrected_title(findingName(activeScan))}
            </h3>
            {activeScan.rejection_reason && (
              <p className="text-sm text-on-surface mt-0.5 break-words">{t.rv_reason} {activeScan.rejection_reason}</p>
            )}
            <p className="text-xs text-on-surface-variant font-medium mt-0.5">{t.rv_corrected_text}</p>
          </div>
        </div>
      ) : !isNormal ? (
        <div className={`p-5 rounded-3xl border-2 shadow-md flex flex-col md:flex-row items-start md:items-center justify-between gap-4 animate-in fade-in duration-300 ${
          isUrgent
            ? 'bg-gradient-to-r from-error/15 via-amber-500/10 to-surface-container-lowest border-error/40'
            : 'bg-amber-500/10 border-amber-500/40'
        }`}>
          <div className="flex items-center gap-3.5">
            <div className={`w-12 h-12 rounded-2xl flex items-center justify-center font-bold text-2xl shrink-0 ${isUrgent ? 'bg-error/20 text-error animate-pulse' : 'bg-amber-500/20 text-amber-700'}`}>
              {isUrgent ? '🚨' : '⚠️'}
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className={`text-white text-[11px] font-bold px-2.5 py-0.5 rounded-full uppercase tracking-wider ${isUrgent ? 'bg-error' : 'bg-amber-600'}`}>
                  {t.rv_priority_title}
                </span>
                <span className={`font-geist font-bold text-xs px-2 py-0.5 rounded-md border ${isUrgent ? 'text-error bg-error/10 border-error/20' : 'text-amber-700 bg-amber-500/10 border-amber-500/20'}`}>
                  {t.rv_priority[urgencyCode] || activeScan.urgency?.urgency_badge}
                </span>
              </div>
              <h3 className="font-geist text-base font-bold text-on-surface mt-1">
                {t.rv_ai_flag(findingName(activeScan), activeScan.probability)}
              </h3>
              {isPending && (
                <p className="text-xs text-on-surface-variant font-medium mt-0.5">
                  {t.rv_priority_action[urgencyCode] || activeScan.urgency?.action_required}
                </p>
              )}
            </div>
          </div>

          {isPending && (
            <span className={`px-3 py-1.5 rounded-xl text-xs font-bold border flex items-center gap-1.5 self-end md:self-auto shrink-0 ${isUrgent ? 'bg-error/15 text-error border-error/30' : 'bg-amber-500/15 text-amber-700 border-amber-500/30'}`}>
              <span aria-hidden="true" className="material-symbols-outlined text-base">warning</span>
              {t.rv_needs_doctor}
            </span>
          )}
        </div>
      ) : (
        <div className="bg-success/10 p-5 rounded-3xl border border-success/30 shadow-sm flex items-center gap-3.5 animate-in fade-in duration-300">
          <div className="w-12 h-12 rounded-2xl bg-success/20 text-success flex items-center justify-center font-bold text-2xl shrink-0">
            ✅
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="bg-success text-white text-[11px] font-bold px-2.5 py-0.5 rounded-full uppercase tracking-wider">
                {t.rv_no_flag}
              </span>
              {isPending && (
                <span className="text-xs font-bold text-success bg-success/15 px-2 py-0.5 rounded-md">
                  {t.rv_needs_doctor}
                </span>
              )}
            </div>
            <h3 className="font-geist text-base font-bold text-on-surface mt-1">
              {t.rv_no_flag_title}
            </h3>
            <p className="text-xs text-on-surface-variant font-medium mt-0.5">
              {t.rv_no_flag_text}
            </p>
          </div>
        </div>
      )}

      {/* Scan Timeline History Selector Bar */}
      {scans.length > 1 && (
        <div className="bg-surface-container-low/60 rounded-2xl p-3 border border-outline-variant/30 flex items-center gap-3 overflow-x-auto w-0 min-w-full">
          <span className="text-xs font-bold text-on-surface-variant uppercase tracking-wider flex items-center gap-1 shrink-0">
            <span aria-hidden="true" className="material-symbols-outlined text-[16px] text-primary">history</span> {t.rv_history}
          </span>
          <div className="flex items-center gap-2">
            {scans.map((scan, idx) => {
              const isSelected = selectedScanIndex === idx;
              return (
                <button
                  key={scan.scan_id}
                  aria-pressed={isSelected}
                  onClick={() => setSelectedScanIndex(idx)}
                  className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer flex items-center gap-2 border shrink-0 whitespace-nowrap ${
                    isSelected
                      ? 'bg-primary text-white border-primary shadow-sm'
                      : 'bg-surface hover:bg-surface-container border-outline-variant/30 text-on-surface'
                  }`}
                >
                  <span aria-hidden="true" className="material-symbols-outlined text-[14px]">
                    {idx === 0 ? 'new_releases' : 'event'}
                  </span>
                  <span>{scan.timestamp}</span>
                  <span className={`text-[10px] px-1.5 py-0.5 rounded-md ${isSelected ? 'bg-white/20' : 'bg-surface-container-high'}`}>
                    {findingWithScore(scan)}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* CT/MRI studies of this patient (experimental): nothing is shown while there are none or CT/MRI is off */}
      {onOpenStudy && <PatientStudies patientId={patient.id} onOpenStudy={onOpenStudy} lang={lang} />}

      {/* 2. MAIN CONTENT AREA */}
      {comparing && (
        /* SIDE-BY-SIDE COMPARISON PANEL */
        <div className="flex flex-col gap-6">
          {/* Comparison Controls Banner */}
          <div className="bg-surface-container-lowest rounded-3xl p-5 border border-outline-variant/30 shadow-sm flex flex-col md:flex-row justify-between items-center gap-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-full bg-secondary/15 flex items-center justify-center text-secondary">
                <span aria-hidden="true" className="material-symbols-outlined">compare_arrows</span>
              </div>
              <div>
                <h3 className="font-geist text-base font-bold text-on-surface">{t.rv_compare_title}</h3>
                <p className="text-xs text-on-surface-variant">{t.rv_compare_text}</p>
              </div>
            </div>

            {/* Select past scan dropdown */}
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor="compare-scan" className="text-xs font-bold text-on-surface-variant">{t.rv_compare_with}</label>
              <select
                id="compare-scan"
                value={compareScanIndex}
                onChange={(e) => setCompareScanIndex(parseInt(e.target.value))}
                className="w-64 max-w-full bg-surface-container-low border border-outline-variant/40 rounded-xl px-3 py-1.5 text-xs font-bold text-on-surface cursor-pointer focus:outline-none"
              >
                {scans.map((s, idx) => (
                  <option key={idx} value={idx} disabled={idx === selectedScanIndex}>
                    {s.timestamp} — {findingWithScore(s)} {idx === selectedScanIndex ? t.rv_current : ''}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Dual Canvas Viewer */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            
            {/* LEFT CANVAS: PAST SCAN */}
            <div className="flex flex-col gap-3">
              <div className="flex flex-wrap gap-2 items-center justify-between px-2">
                <span className="text-xs font-bold text-on-surface-variant flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-secondary"></span>
                  {t.rv_older} {pastScan.timestamp}
                </span>
                <span className="text-xs font-bold px-3 py-1 rounded-full bg-secondary/10 text-secondary border border-secondary/20">
                  {findingWithScore(pastScan)}
                </span>
              </div>

              <div className="bg-black rounded-3xl overflow-hidden relative shadow-lg border border-surface-container-high h-[420px] flex items-center justify-center group">
                <ScanImage
                  key={pastScan.original_image}
                  alt={`${t.rv_older} ${pastScan.timestamp}`}
                  className="w-full h-full object-contain"
                  src={pastScan.original_image}
                  missing={t.rv_no_image}
                />
                <ScanImage
                  key={pastScan.heatmap_image}
                  alt="Grad-CAM"
                  className="w-full h-full object-contain absolute z-20 pointer-events-none transition-opacity duration-300"
                  src={pastScan.heatmap_image}
                  style={{ opacity: leftHeatmapVisible ? leftOpacity / 100 : 0 }}
                />

                <div className="absolute bottom-4 left-4 right-4 z-30 flex items-center justify-between bg-surface/90 backdrop-blur-md rounded-2xl p-3 shadow-md border border-outline-variant/30 text-xs">
                  <button
                    onClick={() => setLeftHeatmapVisible(!leftHeatmapVisible)}
                    aria-pressed={leftHeatmapVisible}
                    className="px-3 py-1.5 bg-secondary text-white rounded-xl font-bold flex items-center gap-1 text-[11px]"
                  >
                    <span aria-hidden="true" className="material-symbols-outlined text-[16px]">{leftHeatmapVisible ? 'visibility' : 'visibility_off'}</span>
                    <span>Grad-CAM</span>
                  </button>
                  <div className="flex items-center gap-2 flex-1 max-w-[140px] ml-auto">
                    <input
                      className="w-full h-1 bg-outline-variant rounded-lg appearance-none cursor-pointer accent-secondary"
                      max="100"
                      min="0"
                      type="range"
                      aria-label={t.label_opacity}
                      value={leftOpacity}
                      onChange={(e) => setLeftOpacity(parseInt(e.target.value))}
                    />
                    <span className="font-bold text-[11px] text-secondary">{leftOpacity}%</span>
                  </div>
                </div>
              </div>
            </div>

            {/* RIGHT CANVAS: CURRENT / NEW SCAN */}
            <div className="flex flex-col gap-3">
              <div className="flex flex-wrap gap-2 items-center justify-between px-2">
                <span className="text-xs font-bold text-on-surface-variant flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-primary"></span>
                  {t.rv_newer} {currentScan.timestamp}
                </span>
                <span className={`text-xs font-bold px-3 py-1 rounded-full border ${(currentScan.diagnosis_eng || currentScan.diagnosis) === 'Norma' ? 'bg-success/10 text-success border-success/20' : 'bg-error/10 text-error border-error/20'}`}>
                  {findingWithScore(currentScan)}
                </span>
              </div>

              <div className="bg-black rounded-3xl overflow-hidden relative shadow-lg border border-surface-container-high h-[420px] flex items-center justify-center group">
                <ScanImage
                  key={currentScan.original_image}
                  alt={`${t.rv_newer} ${currentScan.timestamp}`}
                  className="w-full h-full object-contain"
                  src={currentScan.original_image}
                  missing={t.rv_no_image}
                />
                <ScanImage
                  key={currentScan.heatmap_image}
                  alt="Grad-CAM"
                  className="w-full h-full object-contain absolute z-20 pointer-events-none transition-opacity duration-300"
                  src={currentScan.heatmap_image}
                  style={{ opacity: rightHeatmapVisible ? rightOpacity / 100 : 0 }}
                />

                <div className="absolute bottom-4 left-4 right-4 z-30 flex items-center justify-between bg-surface/90 backdrop-blur-md rounded-2xl p-3 shadow-md border border-outline-variant/30 text-xs">
                  <button
                    onClick={() => setRightHeatmapVisible(!rightHeatmapVisible)}
                    aria-pressed={rightHeatmapVisible}
                    className="px-3 py-1.5 bg-primary text-white rounded-xl font-bold flex items-center gap-1 text-[11px]"
                  >
                    <span aria-hidden="true" className="material-symbols-outlined text-[16px]">{rightHeatmapVisible ? 'visibility' : 'visibility_off'}</span>
                    <span>Grad-CAM</span>
                  </button>
                  <div className="flex items-center gap-2 flex-1 max-w-[140px] ml-auto">
                    <input
                      className="w-full h-1 bg-outline-variant rounded-lg appearance-none cursor-pointer accent-primary"
                      max="100"
                      min="0"
                      type="range"
                      aria-label={t.label_opacity}
                      value={rightOpacity}
                      onChange={(e) => setRightOpacity(parseInt(e.target.value))}
                    />
                    <span className="font-bold text-[11px] text-primary">{rightOpacity}%</span>
                  </div>
                </div>
              </div>
            </div>

          </div>

          {/* Clinical Evolution Comparison Table */}
          <div className="bg-surface-container-lowest rounded-3xl p-6 border border-outline-variant/20 shadow-sm flex flex-col gap-4">
            <h4 className="font-geist text-sm font-bold text-on-surface flex items-center gap-2">
              <span aria-hidden="true" className="material-symbols-outlined text-primary text-[20px]">trending_up</span>
              {t.rv_changes((currentScan.raw_scores || []).length)}
            </h4>
            <p className="text-xs text-on-surface-variant -mt-2">{t.rv_changes_note}</p>

            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
              {(currentScan.raw_scores || []).map((curItem) => {
                const pastItem = (pastScan.raw_scores || []).find(p => p.disease === curItem.disease);
                // An older scan may not have every score: no difference is shown then
                const diff = pastItem ? (curItem.score - pastItem.score) * 100 : null;
                // A lower pathology score is green; for "Norma" it is the other way round
                const worse = curItem.disease === 'Norma' ? -diff : diff;
                const isImproved = worse < -2;
                const isWorsened = worse > 2;

                return (
                  <div key={curItem.disease} className="p-3.5 bg-surface rounded-2xl border border-outline-variant/30 flex flex-col gap-1.5">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-bold text-on-surface">{nameOf(curItem.disease)}</span>
                      <span className={`text-[11px] font-bold px-2 py-0.5 rounded-full ${
                        isImproved ? 'bg-success/15 text-success' : isWorsened ? 'bg-error/15 text-error' : 'bg-surface-container text-on-surface-variant'
                      }`}>
                        {diff === null ? '—' : `${diff > 0 ? '+' : ''}${diff.toFixed(1)}%`}
                      </span>
                    </div>

                    <div className="flex items-center justify-between text-[11px] text-on-surface-variant">
                      <span>{t.rv_old} {pastItem ? `${(pastItem.score * 100).toFixed(1)}%` : '—'}</span>
                      <span aria-hidden="true" className="material-symbols-outlined text-[14px]">arrow_forward</span>
                      <span className="font-bold text-on-surface">{t.rv_new} {(curItem.score * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
      {/* SINGLE SCAN DETAILED VIEW: stays mounted while comparing, so the chat is not lost */}
        <div className={comparing ? 'hidden' : 'grid grid-cols-1 lg:grid-cols-12 gap-6 flex-1'}>
          
          {/* Left Columns: Visualizer and Findings */}
          <div className="lg:col-span-8 flex flex-col gap-6">
            
            {/* Overlapping Canvas Viewer */}
            <div className="bg-black rounded-3xl overflow-hidden relative shadow-xl border border-surface-container-high h-[500px] flex items-center justify-center group">
              {/* Base Image */}
              <ScanImage
                key={activeScan.original_image}
                alt={`${t.av_original} ${activeScan.timestamp}`}
                className="w-full h-full object-contain"
                src={activeScan.original_image}
                missing={t.rv_no_image}
              />
              {/* Heatmap Overlay */}
              <ScanImage
                key={activeHeatmapUrl}
                alt={`Grad-CAM: ${selectedDiseaseName}`}
                className="w-full h-full object-contain absolute z-20 pointer-events-none transition-opacity duration-300"
                src={activeHeatmapUrl}
                style={{ opacity: heatmapVisible ? opacity / 100 : 0 }}
              />

              {loadingDisease && (
                <div className="absolute inset-0 bg-black/60 z-30 flex items-center justify-center backdrop-blur-xs">
                  <div className="flex items-center gap-2 bg-surface px-4 py-2 rounded-full shadow-lg">
                    <span className="w-4 h-4 rounded-full border-2 border-primary border-t-transparent animate-spin"></span>
                    <span className="text-xs font-bold text-on-surface">{t.rv_computing(nameOf(loadingDisease))}</span>
                  </div>
                </div>
              )}

              {/* Float HUD Controls */}
              <div className="absolute bottom-6 left-6 right-6 z-30 flex flex-col sm:flex-row gap-4 items-center justify-between bg-surface/90 backdrop-blur-md rounded-2xl p-4 shadow-lg border border-outline-variant/30">
                <button
                  onClick={() => setHeatmapVisible(!heatmapVisible)}
                  aria-pressed={heatmapVisible}
                  className={`px-4 py-2 rounded-xl text-xs font-bold transition-all flex items-center gap-2 shadow-sm cursor-pointer ${
                    heatmapVisible
                      ? 'bg-secondary text-white hover:bg-secondary/90'
                      : 'bg-surface border border-outline-variant text-on-surface hover:bg-surface-container'
                  }`}
                >
                  <span aria-hidden="true" className="material-symbols-outlined text-[18px]">
                    {heatmapVisible ? 'visibility' : 'visibility_off'}
                  </span>
                  <span>
                    Grad-CAM ({selectedDiseaseName}): {heatmapVisible ? t.rv_hide : t.rv_show}
                  </span>
                </button>
                
                <div className="flex items-center gap-4 flex-1 max-w-xs ml-auto w-full">
                  <span className="text-[11px] font-bold text-on-surface uppercase tracking-wide whitespace-nowrap">{t.label_opacity}</span>
                  <input
                    className="w-full h-1.5 bg-outline-variant rounded-lg appearance-none cursor-pointer accent-secondary"
                    max="100"
                    min="0"
                    type="range"
                    aria-label={t.label_opacity}
                    value={opacity}
                    onChange={(e) => setOpacity(parseInt(e.target.value))}
                  />
                  <span className="text-xs font-bold text-secondary w-8 text-right">{opacity}%</span>
                </div>
              </div>

              {/* Gradient Legends */}
              <div className="absolute top-6 right-6 z-30 bg-surface/90 backdrop-blur-md rounded-xl p-3 shadow-lg border border-outline-variant/30">
                <div className="flex flex-col gap-1.5">
                  <span className="text-[9px] uppercase font-bold text-on-surface-variant tracking-wider">{t.rv_activation} ({selectedDiseaseName})</span>
                  <div className="w-28 h-2.5 bg-gradient-to-r from-blue-600 via-green-400 to-red-600 rounded-full"></div>
                  <div className="flex justify-between text-[9px] font-bold text-on-surface">
                    <span>{t.rv_low}</span>
                    <span>{t.rv_high}</span>
                  </div>
                </div>
              </div>
            </div>

            {heatmapNotice && (
              <p role="alert" className="text-xs font-semibold text-error bg-error/10 rounded-xl px-4 py-2 -mt-3">{heatmapNotice.text}</p>
            )}

            {/* Diagnostic Details Area */}
            <div className="bg-surface-container-lowest rounded-3xl p-6 shadow-sm border border-outline-variant/20 relative overflow-hidden">
              <div className="flex flex-wrap gap-3 items-center justify-between border-b border-surface-container-high pb-4 mb-4">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-full bg-secondary/15 flex items-center justify-center text-secondary">
                    <span aria-hidden="true" className="material-symbols-outlined">stethoscope</span>
                  </div>
                  <h3 className="text-base font-bold text-on-surface">{t.rv_ai_summary}</h3>
                </div>
                
                {/* Segmented Tab */}
                <div className="flex flex-wrap bg-surface-container-low p-1 rounded-xl border border-outline-variant/50">
                  <button
                    onClick={() => setActiveSegmentTab('simple')}
                    className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all cursor-pointer ${
                      activeSegmentTab === 'simple'
                        ? 'bg-white shadow-sm text-primary font-bold'
                        : 'text-on-surface-variant hover:text-on-surface'
                    }`}
                  >
                    {t.tab_simple}
                  </button>
                  {rawScores.length > 0 && (
                    <button
                      onClick={() => setActiveSegmentTab('raw_scores')}
                      className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all cursor-pointer ${
                        activeSegmentTab === 'raw_scores'
                          ? 'bg-white shadow-sm text-primary font-bold'
                          : 'text-on-surface-variant hover:text-on-surface'
                      }`}
                    >
                      {t.rv_raw_scores}
                    </button>
                  )}
                  <button
                    onClick={() => setActiveSegmentTab('technical')}
                    className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all cursor-pointer ${
                      activeSegmentTab === 'technical'
                        ? 'bg-white shadow-sm text-primary font-bold'
                        : 'text-on-surface-variant hover:text-on-surface'
                    }`}
                  >
                    {t.tab_technical}
                  </button>
                </div>
              </div>

              {/* TAB CONTENT: Raw Scores Interactive Selector */}
              {activeSegmentTab === 'raw_scores' && (
                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
                  {shownScores.map((item) => {
                    const isSelected = selectedDisease === item.disease;
                    const pct = Math.min(Math.max(Math.round(item.score * 100), 0), 100);
                    return (
                      <button
                        key={item.disease}
                        aria-pressed={isSelected}
                        onClick={() => handleSelectDisease(item.disease)}
                        className={`p-3 rounded-2xl border text-left transition-all cursor-pointer flex flex-col gap-2 ${
                          isSelected
                            ? 'bg-primary/10 border-primary text-primary shadow-sm ring-2 ring-primary/20'
                            : 'bg-surface hover:bg-surface-container border-outline-variant/30 text-on-surface'
                        }`}
                      >
                        <div className="flex justify-between items-center w-full">
                          <div className="flex flex-col truncate pr-2">
                            <span className="text-xs font-bold leading-tight whitespace-normal">{nameOf(item.disease)}</span>
                            <span className="text-[10px] text-on-surface-variant/70 font-medium truncate">{item.disease}</span>
                          </div>
                          <span className="text-xs font-mono font-semibold">{item.score.toFixed(3)}</span>
                        </div>
                        <div className="w-full bg-outline-variant/30 h-1.5 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${isSelected ? 'bg-primary' : 'bg-secondary/70'}`}
                            style={{ width: `${Math.max(pct, 4)}%` }}
                          ></div>
                        </div>
                      </button>
                    );
                  })}
                  <button type="button" onClick={() => setAllScores(!allScores)} aria-expanded={allScores} className="p-3 text-left text-xs font-bold text-primary underline cursor-pointer">
                    {allScores ? t.scores_less : t.scores_all}
                  </button>
                </div>
              )}

              {/* TAB CONTENT: Simple descriptions */}
              {activeSegmentTab === 'simple' && (
                <div className="space-y-4">
                  {t.rv_server_text && <p className="text-xs italic text-on-surface-variant">{t.rv_server_text}</p>}
                  <div className="p-4 bg-success/5 rounded-2xl border border-success/15">
                    <div className="flex gap-3">
                      <span aria-hidden="true" className="material-symbols-outlined text-success mt-0.5">check_circle</span>
                      <div>
                        <h4 className="text-xs font-bold text-on-surface mb-1 font-geist">{t.rv_summary}</h4>
                        <p className="text-sm text-on-surface-variant leading-relaxed">
                          {findings.summary}
                        </p>
                      </div>
                    </div>
                  </div>

                  <div className="p-4 bg-secondary/5 rounded-2xl border border-secondary/15">
                    <div className="flex gap-3">
                      <span aria-hidden="true" className="material-symbols-outlined text-secondary mt-0.5">lightbulb</span>
                      <div>
                        <h4 className="text-xs font-bold text-on-surface mb-1 font-geist">{t.rv_plain}</h4>
                        <p className="text-sm text-on-surface-variant leading-relaxed">
                          {findings.simple_lang}
                        </p>
                      </div>
                    </div>
                  </div>

                  <div className="p-4 bg-primary/5 rounded-2xl border border-primary/15">
                    <div className="flex gap-3">
                      <span aria-hidden="true" className="material-symbols-outlined text-primary mt-0.5">medical_services</span>
                      <div>
                        <h4 className="text-xs font-bold text-on-surface mb-1 font-geist">{t.rv_advice}</h4>
                        <ul className="text-sm text-on-surface-variant space-y-1.5 mt-2">
                          {(findings.precautions || []).map((prec, idx) => (
                            <li key={idx} className="flex items-center gap-2">
                              <span className="w-1.5 h-1.5 rounded-full bg-primary/50"></span>
                              <span>{prec}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* TAB CONTENT: Technical reports */}
              {activeSegmentTab === 'technical' && (
                <div className="p-4 bg-surface rounded-2xl border border-outline-variant/30 leading-relaxed text-sm text-on-surface-variant">
                  <p className="font-mono text-xs whitespace-pre-wrap">{findings.technical}</p>
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Chatbot box & Action approval drawers */}
          <div className="lg:col-span-4 flex flex-col gap-6">
            
            <ChatPanel patient={patient} scans={scans} scanIndex={selectedScanIndex} activeScan={activeScan} lang={lang} />

            {/* Action Approval Drawer */}
            <div className="bg-surface-container-high rounded-[2rem] p-6 border border-outline-variant/50 shadow-inner flex flex-col gap-4">
              <div className="flex items-center gap-3">
                <span className="relative flex h-3.5 w-3.5">
                  {isPending && (
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#eca52b] opacity-75"></span>
                  )}
                  <span className={`relative inline-flex rounded-full h-3.5 w-3.5 ${
                    isApproved ? 'bg-success' : corrected ? 'bg-error' : 'bg-[#eca52b]'
                  }`}></span>
                </span>
                <span className="text-xs font-bold text-on-surface">
                  {isApproved ? t.rv_approved_state : corrected ? t.rv_corrected_title(findingName(activeScan)) : t.rv_awaiting}
                </span>
              </div>

              {reviewNotice && !showDisapproveModal && (
                <p role={reviewNotice.ok ? 'status' : 'alert'} className={`text-xs font-semibold rounded-xl px-3 py-2 ${
                  reviewNotice.ok ? 'bg-success/10 text-success' : 'bg-error/10 text-error'
                }`}>
                  {reviewNotice.text}
                </p>
              )}

              {/* Review buttons follow the scan on screen, not the patient's latest scan */}
              {isPending ? (
                <div className="flex flex-col gap-2.5">
                  <button
                    onClick={handleApprove}
                    disabled={isSubmitting}
                    className="disabled:opacity-50 w-full py-3.5 bg-success hover:bg-success/90 text-white rounded-2xl text-xs font-bold transition-all flex items-center justify-center gap-2 shadow-md cursor-pointer"
                  >
                    <span aria-hidden="true" className="material-symbols-outlined text-[18px]">check_circle</span>
                    <span>{t.rv_approve}</span>
                  </button>

                  <button
                    onClick={openDisapproveModal}
                    className="w-full py-3 bg-error/10 hover:bg-error/20 text-error border border-error/30 rounded-2xl text-xs font-bold transition-all flex items-center justify-center gap-2 cursor-pointer"
                  >
                    <span aria-hidden="true" className="material-symbols-outlined text-[18px]">cancel</span>
                    <span>{t.rv_reject}</span>
                  </button>
                </div>
              ) : (
                <div className="flex flex-col gap-3 mt-2 pt-4 border-t border-outline-variant/30">
                  {/* The report opens ready to print: the print dialog also saves it as a PDF */}
                  <button
                    onClick={() => openReport(patient.id, activeScan.scan_id)}
                    className="w-full bg-secondary text-white py-3.5 px-4 rounded-xl text-xs font-bold flex items-center justify-center gap-2 hover:bg-secondary/90 transition-colors shadow-sm cursor-pointer"
                  >
                    <span aria-hidden="true" className="material-symbols-outlined text-[18px]">print</span> {t.rv_pdf}
                  </button>
                </div>
              )}
            </div>

          </div>
        </div>

      {/* DOCTOR DIAGNOSIS CORRECTION MODAL */}
      {showDisapproveModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="reject-title"
          onKeyDown={(e) => e.key === 'Escape' && setShowDisapproveModal(false)}
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div className="bg-surface-container-lowest rounded-3xl p-6 shadow-2xl max-w-lg w-full max-h-full overflow-y-auto border border-outline-variant/30 flex flex-col gap-5">
            
            <div className="flex items-center justify-between border-b border-surface-container-high pb-3">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-full bg-error/10 flex items-center justify-center text-error">
                  <span aria-hidden="true" className="material-symbols-outlined">edit_note</span>
                </div>
                <div>
                  <h3 id="reject-title" className="font-geist text-lg font-bold text-on-surface">{t.rv_reject_title}</h3>
                  <p className="text-xs text-on-surface-variant">{t.rv_reject_text}</p>
                </div>
              </div>
              <button 
                aria-label={t.pt_close}
                onClick={() => setShowDisapproveModal(false)}
                className="w-8 h-8 shrink-0 cursor-pointer rounded-full hover:bg-surface-container-high flex items-center justify-center text-on-surface-variant"
              >
                <span aria-hidden="true" className="material-symbols-outlined text-[20px]">close</span>
              </button>
            </div>

            <form onSubmit={handleDisapproveSubmit} className="flex flex-col gap-4">
              {/* Current AI Diagnosis Badge */}
              <div className="p-3 bg-surface-container-low rounded-2xl border border-outline-variant/30 flex items-center justify-between">
                <span className="text-xs font-semibold text-on-surface-variant">{t.rv_ai_suggestion}</span>
                <span className="text-xs font-bold text-error bg-error/10 px-3 py-1 rounded-full border border-error/20">
                  {findingWithScore(activeScan)}
                </span>
              </div>

              {/* Disease Dropdown Selector */}
              <div className="flex flex-col gap-1.5">
                <label htmlFor="correct-finding" className="text-xs font-bold text-on-surface-variant">{t.rv_correct_label}</label>
                <select
                  id="correct-finding"
                  autoFocus
                  required
                  value={correctDisease}
                  onChange={(e) => setCorrectDisease(e.target.value)}
                  className="w-full bg-surface border border-outline-variant/40 rounded-2xl p-3 text-xs focus:ring-2 focus:ring-primary/20 outline-none font-semibold text-on-surface"
                >
                  <option value="" disabled>{t.rv_choose}</option>
                  {CORRECT_OPTIONS.map((name) => (
                    <option key={name} value={name}>{nameOf(name)}</option>
                  ))}
                  <option value="Norma">{nameOf('Norma')}</option>
                  <option value="CUSTOM">{t.rv_other}</option>
                </select>
              </div>

              {/* Custom Disease Input */}
              {correctDisease === 'CUSTOM' && (
                <div className="flex flex-col gap-1">
                  <label htmlFor="custom-finding" className="text-xs font-bold text-on-surface-variant">{t.rv_other_label}</label>
                  <input
                    id="custom-finding"
                    type="text"
                    required
                    value={customDiseaseInput}
                    onChange={(e) => setCustomDiseaseInput(e.target.value)}
                    placeholder={t.rv_other_example}
                    className="w-full bg-surface border border-outline-variant/40 rounded-2xl p-3 text-xs focus:ring-2 focus:ring-primary/20 outline-none"
                  />
                </div>
              )}

              {/* Rejection Reason Textarea */}
              <div className="flex flex-col gap-1">
                <label htmlFor="reject-reason" className="text-xs font-bold text-on-surface-variant">{t.rv_reason_label}</label>
                <textarea
                  id="reject-reason"
                  rows={3}
                  value={rejectionReason}
                  onChange={(e) => setRejectionReason(e.target.value)}
                  className="w-full bg-surface border border-outline-variant/40 rounded-2xl p-3 text-xs focus:ring-2 focus:ring-primary/20 outline-none resize-none"
                />
              </div>

              {reviewNotice && !reviewNotice.ok && <p role="alert" className="text-xs font-semibold text-error">{reviewNotice.text}</p>}

              {/* Action Buttons */}
              <div className="flex items-center justify-end gap-3 pt-3 border-t border-surface-container-high">
                <button
                  type="button"
                  onClick={() => setShowDisapproveModal(false)}
                  className="px-5 py-2.5 rounded-full text-xs font-semibold text-on-surface-variant hover:bg-surface-container-high"
                >
                  {t.btn_cancel}
                </button>
                <button
                  type="submit"
                  disabled={isSubmitting || !correctDisease || (correctDisease === 'CUSTOM' && !customDiseaseInput.trim())}
                  className="px-6 py-2.5 rounded-full bg-error text-white text-xs font-bold shadow-md hover:bg-error/90 disabled:opacity-50 flex items-center gap-2 cursor-pointer"
                >
                  {isSubmitting && <span className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin"></span>}
                  <span>{t.rv_save_correction}</span>
                </button>
              </div>
            </form>

          </div>
        </div>
      )}
    </div>
  );
}
