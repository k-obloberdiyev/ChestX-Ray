import React, { useState, useEffect } from 'react';
import { translations, getPathologyTranslation } from '../i18n';
import { apiFetch, openReport } from '../api';
import { ScanImage, isCorrected } from './ResultView';
import { ArchiveStudies } from './StudyList';

export default function ArchiveView({ onSelectPatient, patients = [], onOpenStudy, lang = 'uz' }) {
  const t = translations[lang] || translations.uz;
  // The server stores Uzbek values: show them in the interface language
  const sv = (value) => t.server_values[value] || value;
  const findingName = (scan) =>
    lang === 'uz' ? scan.diagnosis : sv(getPathologyTranslation(scan.diagnosis_eng || scan.diagnosis, lang));
  const isNormalScan = (scan) => (scan.diagnosis_eng || scan.diagnosis) === 'Norma';
  // The score belongs to the AI suggestion, so it is not shown next to a diagnosis the doctor entered
  const scoreText = (scan) => (isCorrected(scan) ? '—' : `${scan.probability}%`);

  const [scans, setScans] = useState([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState('');
  const [pathologyFilter, setPathologyFilter] = useState('barchasi');
  const [sortOrder, setSortOrder] = useState('newest'); // 'newest' | 'oldest'
  const [selectedScanModal, setSelectedScanModal] = useState(null);
  const [error, setError] = useState('');

  const fetchScans = async () => {
    try {
      setLoading(true);
      setError('');
      const res = await apiFetch('/api/scans');
      if (!res.ok) throw new Error(res.statusText);
      setScans(await res.json());
    } catch (e) {
      setError('av_load_error');
      console.error("Arxiv skanerlarini yuklashda xatolik:", e);
    } finally {
      setLoading(false);
    }
  };

  // Open the full result page on this scan. The page needs the whole patient, the archive only has scans.
  const openResult = async (scan) => {
    setError('');
    try {
      const res = await apiFetch(`/api/patient/${encodeURIComponent(scan.patient_id)}`);
      if (!res.ok) throw new Error(res.statusText);
      onSelectPatient({ ...(await res.json()), open_scan_id: scan.scan_id });
    } catch (e) {
      console.error("Natijani ochishda xatolik:", e);
      setSelectedScanModal(null);
      setError('av_open_error');
    }
  };

  useEffect(() => {
    fetchScans();
  }, []);

  // Compute stats
  const totalScans = scans.length;
  const approvedScans = scans.filter((s) => s.status === 'Tasdiqlangan').length;
  const pathologyScans = scans.filter((s) => !isNormalScan(s)).length;
  const heatmapScans = scans.filter((s) => s.heatmap_image).length;

  // Filter & Sort scans strictly (Newest date first by default)
  const filteredScans = scans
    .filter((scan) => {
      const query = searchTerm.trim().toLowerCase();
      const matchesSearch = [
        scan.scan_id, scan.patient_name, scan.patient_id, scan.patient_phone, scan.diagnosis, findingName(scan),
      ].some((value) => value?.toLowerCase().includes(query));

      if (!matchesSearch) return false;

      if (pathologyFilter === 'patologiya') return !isNormalScan(scan);
      if (pathologyFilter === 'norma') return isNormalScan(scan);
      if (pathologyFilter === 'tasdiqlangan') return scan.status === 'Tasdiqlangan';
      return true;
    })
    // Scan ids increase with every upload, so they give the true upload order
    .sort((a, b) => (sortOrder === 'newest' ? b.id - a.id : a.id - b.id));

  return (
    <div className="flex-1 flex flex-col gap-6">
      {/* Archive Repository Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 bg-surface-container-lowest p-6 rounded-3xl border border-outline-variant/30 shadow-sm">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="font-geist text-2xl font-bold text-primary">{t.archive_title}</h2>
            <span className="bg-primary/10 text-primary text-xs font-bold px-3 py-1 rounded-full border border-primary/20">
              {t.av_count(totalScans)}
            </span>
          </div>
          <p className="text-xs text-on-surface-variant mt-1">
            {t.archive_subtitle}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {/* Date Sort Toggle */}
          <button
            onClick={() => setSortOrder(sortOrder === 'newest' ? 'oldest' : 'newest')}
            className="px-3 py-2 bg-primary/10 text-primary hover:bg-primary/20 rounded-2xl text-xs font-bold flex items-center gap-1.5 transition-all cursor-pointer border border-primary/20"
          >
            <span aria-hidden="true" className="material-symbols-outlined text-base">swap_vert</span>
            <span>{sortOrder === 'newest' ? t.av_newest : t.av_oldest}</span>
          </button>

          <button
            onClick={fetchScans}
            className="px-4 py-2 bg-surface-container-high hover:bg-surface-container-highest text-on-surface rounded-2xl text-xs font-bold flex items-center gap-2 transition-all cursor-pointer"
          >
            <span aria-hidden="true" className="material-symbols-outlined text-lg">refresh</span>
            {t.av_refresh}
          </button>
        </div>
      </div>

      {/* Summary Metrics Bar */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-surface-container-lowest p-4 rounded-2xl border border-outline-variant/30 shadow-sm flex items-center gap-3">
          <div className="p-3 bg-primary/10 text-primary rounded-xl">
            <span aria-hidden="true" className="material-symbols-outlined">folder_zip</span>
          </div>
          <div>
            <div className="text-xs text-on-surface-variant font-medium">{t.av_total}</div>
            <div className="font-geist font-bold text-xl text-on-surface">{totalScans}</div>
          </div>
        </div>

        <div className="bg-surface-container-lowest p-4 rounded-2xl border border-outline-variant/30 shadow-sm flex items-center gap-3">
          <div className="p-3 bg-success/10 text-success rounded-xl">
            <span aria-hidden="true" className="material-symbols-outlined">verified</span>
          </div>
          <div>
            <div className="text-xs text-on-surface-variant font-medium">{t.status_approved}</div>
            <div className="font-geist font-bold text-xl text-success">{approvedScans}</div>
          </div>
        </div>

        <div className="bg-surface-container-lowest p-4 rounded-2xl border border-outline-variant/30 shadow-sm flex items-center gap-3">
          <div className="p-3 bg-error/10 text-error rounded-xl">
            <span aria-hidden="true" className="material-symbols-outlined">radiology</span>
          </div>
          <div>
            <div className="text-xs text-on-surface-variant font-medium">{t.av_flagged}</div>
            <div className="font-geist font-bold text-xl text-error">{pathologyScans}</div>
          </div>
        </div>

        <div className="bg-surface-container-lowest p-4 rounded-2xl border border-outline-variant/30 shadow-sm flex items-center gap-3">
          <div className="p-3 bg-secondary/10 text-secondary rounded-xl">
            <span aria-hidden="true" className="material-symbols-outlined">thermostat</span>
          </div>
          <div>
            <div className="text-xs text-on-surface-variant font-medium">Grad-CAM</div>
            <div className="font-geist font-bold text-xl text-secondary">{heatmapScans}</div>
          </div>
        </div>
      </div>

      {/* Controls: Search & Filter */}
      <div className="flex flex-col sm:flex-row items-center justify-between gap-4 bg-surface-container-lowest p-4 rounded-2xl border border-outline-variant/30">
        <div className="relative w-full sm:w-80">
          <span aria-hidden="true" className="material-symbols-outlined absolute left-3.5 top-1/2 -translate-y-1/2 text-on-surface-variant text-lg">
            search
          </span>
          <input
            type="text"
            placeholder={t.av_search}
            aria-label={t.av_search}
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-10 pr-4 py-2 bg-surface-container-low border border-outline-variant/50 rounded-xl text-xs font-medium focus:outline-none focus:border-primary text-on-surface placeholder:text-on-surface-variant/60"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto">
          <button
            onClick={() => setPathologyFilter('barchasi')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              pathologyFilter === 'barchasi'
                ? 'bg-primary text-white shadow-sm'
                : 'bg-surface-container-high text-on-surface-variant hover:bg-surface-container-highest'
            }`}
          >
            {t.pt_filter_all} ({totalScans})
          </button>
          <button
            onClick={() => setPathologyFilter('patologiya')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              pathologyFilter === 'patologiya'
                ? 'bg-error text-white shadow-sm'
                : 'bg-error/10 text-error hover:bg-error/20'
            }`}
          >
            {t.av_flagged} ({pathologyScans})
          </button>
          <button
            onClick={() => setPathologyFilter('norma')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              pathologyFilter === 'norma'
                ? 'bg-success text-white shadow-sm'
                : 'bg-success/10 text-success hover:bg-success/20'
            }`}
          >
            {t.av_normal} ({totalScans - pathologyScans})
          </button>
          <button
            onClick={() => setPathologyFilter('tasdiqlangan')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              pathologyFilter === 'tasdiqlangan'
                ? 'bg-secondary text-white shadow-sm'
                : 'bg-secondary/10 text-secondary hover:bg-secondary/20'
            }`}
          >
            {t.status_approved} ({approvedScans})
          </button>
        </div>
      </div>

      {error && <p role="alert" className="text-xs font-semibold text-error bg-error/10 rounded-xl px-4 py-2">{t[error]}</p>}

      {/* Archive Scans Table (Chronological Log) */}
      <div className="bg-surface-container-lowest rounded-3xl shadow-xl overflow-hidden border border-outline-variant/30">
        <div className="overflow-x-auto w-0 min-w-full">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="bg-surface-container-low text-xs font-bold text-on-surface-variant uppercase tracking-wider border-b border-outline-variant/50">
                <th className="p-4">{t.table_date} {sortOrder === 'newest' ? '⬇' : '⬆'}</th>
                <th className="p-4">{t.table_scan_id}</th>
                <th className="p-4">{t.table_patient}</th>
                <th className="p-4">{t.table_preview}</th>
                <th className="p-4">{t.av_finding}</th>
                <th className="p-4">{t.av_score}</th>
                <th className="p-4">{t.table_status}</th>
                <th className="p-4 text-right">{t.table_actions}</th>
              </tr>
            </thead>
            <tbody className="text-sm divide-y divide-outline-variant/20">
              {loading ? (
                <tr>
                  <td colSpan="8" className="p-8 text-center text-on-surface-variant font-medium">
                    {t.av_loading}
                  </td>
                </tr>
              ) : filteredScans.length > 0 ? (
                filteredScans.map((scan, idx) => {
                  const isApproved = scan.status === 'Tasdiqlangan';
                  const isNormal = isNormalScan(scan);
                  const badge = t.rv_priority[scan.urgency?.urgency_code];

                  return (
                    <tr
                      key={scan.scan_id || idx}
                      className="hover:bg-surface-container-low transition-colors"
                    >
                      {/* Date & Time */}
                      <td className="p-4">
                        <div className="font-semibold text-xs text-on-surface">{scan.timestamp}</div>
                      </td>

                      {/* Scan ID */}
                      <td className="p-4">
                        <span className="font-mono font-bold text-xs text-primary whitespace-nowrap">{scan.scan_id || 'SCAN-REG'}</span>
                      </td>

                      {/* Patient Info */}
                      <td className="p-4">
                        <div className="font-bold text-on-surface">{scan.patient_name}</div>
                        <div className="text-xs text-on-surface-variant font-mono">
                          {scan.patient_id} • <span className="whitespace-nowrap">{t.pt_years(scan.patient_age)}</span>
                        </div>
                      </td>

                      {/* Visual Heatmap Thumbnail */}
                      <td className="p-4">
                        {scan.heatmap_image ? (
                          <button
                            onClick={() => setSelectedScanModal(scan)}
                            aria-label={`${t.av_view}: ${scan.scan_id}`}
                            className="block w-12 h-12 rounded-xl overflow-hidden border border-outline-variant/40 relative cursor-pointer group shadow-sm"
                          >
                            <img
                              src={scan.heatmap_image}
                              alt=""
                              onError={(e) => { e.target.style.visibility = 'hidden'; }}
                              className="w-full h-full object-cover group-hover:scale-110 transition-transform"
                            />
                            <div className="absolute inset-0 bg-black/30 opacity-0 group-hover:opacity-100 flex items-center justify-center transition-opacity">
                              <span aria-hidden="true" className="material-symbols-outlined text-white text-base">visibility</span>
                            </div>
                          </button>
                        ) : (
                          <span className="text-xs text-on-surface-variant italic">{t.rv_no_heatmap}</span>
                        )}
                      </td>

                      {/* Diagnosis & Urgency */}
                      <td className="p-4">
                        <div className="flex flex-col gap-1 items-start">
                          <span
                            className={`px-3 py-1 rounded-full text-xs font-bold inline-block ${
                              isNormal ? 'bg-success/10 text-success' : 'bg-error/10 text-error'
                            }`}
                          >
                            {findingName(scan)}
                          </span>
                          {/* The priority belongs to the AI suggestion: gone once a doctor corrected it */}
                          {!isNormal && badge && !isCorrected(scan) && (
                            <span className="text-[10px] font-bold text-error bg-error/10 px-2 py-0.5 rounded-md border border-error/20">
                              {badge}
                            </span>
                          )}
                        </div>
                      </td>

                      {/* Probability Score */}
                      <td className="p-4 font-bold text-secondary">{scoreText(scan)}</td>

                      {/* Approval Status */}
                      <td className="p-4">
                        <div>
                          <span
                            className={`px-2.5 py-0.5 rounded-full border text-[11px] font-bold inline-block ${
                              isApproved
                                ? 'bg-success/15 border-success/30 text-success'
                                : 'bg-amber-500/15 border-amber-500/30 text-amber-700'
                            }`}
                          >
                            {sv(scan.status || "Ko'rik kutilmoqda")}
                          </span>
                          {scan.approved_by && (
                            <div className="text-[10px] text-on-surface-variant font-medium mt-0.5">
                              {scan.approved_by}
                            </div>
                          )}
                        </div>
                      </td>

                      {/* Actions */}
                      <td className="p-4 text-right">
                        <div className="flex items-center justify-end gap-2">
                          <button
                            onClick={() => setSelectedScanModal(scan)}
                            title={t.av_view}
                            aria-label={`${t.av_view}: ${scan.scan_id}`}
                            className="p-2 bg-surface-container-high hover:bg-surface-container-highest text-on-surface rounded-xl text-xs font-bold transition-all cursor-pointer"
                          >
                            <span aria-hidden="true" className="material-symbols-outlined text-base">preview</span>
                          </button>

                          <button
                            onClick={() => openResult(scan)}
                            title={t.av_open}
                            aria-label={`${t.av_open}: ${scan.scan_id}`}
                            className="p-2 bg-surface-container-high hover:bg-surface-container-highest text-on-surface rounded-xl text-xs font-bold transition-all cursor-pointer"
                          >
                            <span aria-hidden="true" className="material-symbols-outlined text-base">open_in_new</span>
                          </button>

                          <button
                            onClick={() => openReport(scan.patient_id, scan.scan_id)}
                            title={t.av_pdf}
                            aria-label={`${t.av_pdf}: ${scan.scan_id}`}
                            className="p-2 bg-primary/10 text-primary hover:bg-primary/20 rounded-xl text-xs font-bold transition-all cursor-pointer"
                          >
                            <span aria-hidden="true" className="material-symbols-outlined text-base">picture_as_pdf</span>
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              ) : (
                <tr>
                  <td colSpan="8" className="p-8 text-center text-on-surface-variant font-medium">
                    {error === 'av_load_error' ? '—' : t.av_empty}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* CT/MRI studies (experimental); nothing while CT/MRI is switched off */}
      {onOpenStudy && <ArchiveStudies patients={patients} onOpenStudy={onOpenStudy} searchTerm={searchTerm} lang={lang} />}

      {/* Scan Quick View Modal */}
      {selectedScanModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="scan-view-title"
          onKeyDown={(e) => e.key === 'Escape' && setSelectedScanModal(null)}
          className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div className="bg-surface-container-lowest rounded-3xl max-w-3xl w-full max-h-full p-6 border border-outline-variant/30 shadow-2xl overflow-y-auto animate-in fade-in zoom-in duration-200">
            <div className="flex items-center justify-between pb-4 border-b border-outline-variant/30">
              <div>
                <h3 id="scan-view-title" className="font-geist text-lg font-bold text-primary flex items-center gap-2">
                  <span aria-hidden="true" className="material-symbols-outlined text-xl">folder_zip</span>
                  {t.av_original}: {selectedScanModal.scan_id}
                </h3>
                <p className="text-xs text-on-surface-variant font-medium">
                  <span className="font-bold text-on-surface">{selectedScanModal.patient_name}</span> ({selectedScanModal.patient_id}) • {selectedScanModal.timestamp}
                </p>
              </div>

              <button
                autoFocus
                aria-label={t.pt_close}
                onClick={() => setSelectedScanModal(null)}
                className="p-2 hover:bg-surface-container-high rounded-full transition-colors cursor-pointer"
              >
                <span aria-hidden="true" className="material-symbols-outlined">close</span>
              </button>
            </div>

            {/* Images Side-by-side View */}
            <div className="py-4 space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {/* Original Image */}
                <div className="bg-surface-container-low p-3 rounded-2xl border border-outline-variant/20 flex flex-col items-center">
                  <span className="text-xs font-bold text-on-surface-variant mb-2">{t.av_original}</span>
                  <div className="w-full h-52 rounded-xl bg-black flex items-center justify-center">
                    <ScanImage
                      src={selectedScanModal.original_image}
                      alt={t.av_original}
                      className="w-full h-full object-contain"
                      missing={t.rv_no_image}
                    />
                  </div>
                </div>

                {/* Grad-CAM Heatmap Image */}
                <div className="bg-surface-container-low p-3 rounded-2xl border border-outline-variant/20 flex flex-col items-center">
                  <span className="text-xs font-bold text-secondary mb-2">{t.av_heatmap}</span>
                  <div className="w-full h-52 rounded-xl bg-black flex items-center justify-center">
                    <ScanImage
                      src={selectedScanModal.heatmap_image}
                      alt={t.av_heatmap}
                      className="w-full h-full object-contain"
                      missing={t.rv_no_heatmap}
                    />
                  </div>
                </div>
              </div>

              {/* Diagnosis Summary */}
              <div className="bg-surface-container-low p-4 rounded-2xl border border-outline-variant/20 flex flex-wrap gap-3 items-center justify-between">
                <div>
                  <div className="text-xs text-on-surface-variant font-medium">{t.av_finding}:</div>
                  <div className="font-geist font-bold text-base text-on-surface">{findingName(selectedScanModal)}</div>
                </div>
                <div>
                  <div className="text-xs text-on-surface-variant font-medium">{t.av_score}:</div>
                  <div className="font-geist font-bold text-base text-secondary">{scoreText(selectedScanModal)}</div>
                </div>
                <div>
                  <div className="text-xs text-on-surface-variant font-medium">{t.table_status}:</div>
                  <div className={`font-bold text-xs ${selectedScanModal.status === 'Tasdiqlangan' ? 'text-success' : 'text-amber-700'}`}>{sv(selectedScanModal.status || "Ko'rik kutilmoqda")}</div>
                </div>
              </div>
            </div>

            {/* Modal Actions */}
            <div className="pt-4 border-t border-outline-variant/30 flex flex-wrap items-center justify-end gap-3">
              <button
                onClick={() => setSelectedScanModal(null)}
                className="px-4 py-2 bg-surface-container-high text-on-surface rounded-xl text-xs font-bold hover:bg-surface-container-highest cursor-pointer"
              >
                {t.pt_close}
              </button>
              <button
                onClick={() => openResult(selectedScanModal)}
                className="px-4 py-2 bg-surface-container-high text-on-surface rounded-xl text-xs font-bold hover:bg-surface-container-highest cursor-pointer"
              >
                {t.av_open}
              </button>
              <button
                onClick={() => openReport(selectedScanModal.patient_id, selectedScanModal.scan_id)}
                className="px-5 py-2 bg-primary text-white rounded-xl text-xs font-bold hover:bg-primary-container shadow-md flex items-center gap-1.5 cursor-pointer"
              >
                <span aria-hidden="true" className="material-symbols-outlined text-base">picture_as_pdf</span>
                {t.av_pdf}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
