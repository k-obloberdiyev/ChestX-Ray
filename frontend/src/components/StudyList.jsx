import React, { useEffect, useState } from 'react';
import { translations } from '../i18n';
import { apiFetch } from '../api';
import { getStudiesStatus, modalityName, studyDate } from '../studies';

// Lists of CT/MRI studies (experimental) for the patient pages and the archive. While CT/MRI is switched off
// on the server they render nothing, so the X-ray pages look exactly as before.

const newestFirst = (a, b) => String(b.created_at).localeCompare(String(a.created_at));

const fetchStudies = (patientId) => apiFetch(`/api/patients/${encodeURIComponent(patientId)}/studies`)
  .then((res) => (res.ok ? res.json() : Promise.reject(new Error(res.statusText))));

function ModalityBadge({ modality, t }) {
  return (
    <span className={`shrink-0 w-12 h-10 rounded-xl flex items-center justify-center font-geist font-bold text-sm border ${
      modality === 'CT' ? 'bg-primary/10 text-primary border-primary/20' : 'bg-secondary/10 text-secondary border-secondary/20'
    }`}>
      {modalityName(modality, t)}
    </span>
  );
}

function StudyRow({ study, onOpen, t }) {
  return (
    <div className="p-3 bg-surface-container-low rounded-xl border border-outline-variant/20 flex items-center gap-3 text-xs">
      <ModalityBadge modality={study.modality} t={t} />
      <div className="min-w-0 flex-1">
        <div className="font-bold text-on-surface break-words">{study.description || study.body_part || modalityName(study.modality, t)}</div>
        <div className="text-on-surface-variant text-[11px] flex flex-wrap gap-x-2">
          <span>{studyDate(study.created_at)}</span>
          <span>{t.vol_slices}: {study.n_slices}</span>
          <span className="font-bold text-amber-700">{t.vol_exp_tag}</span>
        </div>
      </div>
      <button
        type="button"
        onClick={() => onOpen(study)}
        className="shrink-0 px-3 py-2 bg-primary text-white rounded-xl text-[11px] font-bold hover:bg-primary-container flex items-center gap-1 cursor-pointer shadow-sm"
      >
        {t.btn_open_study}
        <span aria-hidden="true" className="material-symbols-outlined text-base">arrow_forward</span>
      </button>
    </div>
  );
}

// One patient's studies. Hidden when there are none, unless showEmpty (the patient card says so then).
export function PatientStudies({ patientId, onOpenStudy, lang = 'uz', showEmpty = false, framed = true }) {
  const t = translations[lang] || translations.uz;
  const [enabled, setEnabled] = useState(false);
  const [studies, setStudies] = useState(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let stale = false;
    setStudies(null);
    setError(false);
    getStudiesStatus().then((status) => {
      if (stale) return;
      setEnabled(status.enabled);
      if (!status.enabled) return;
      fetchStudies(patientId)
        .then((list) => { if (!stale) setStudies([...list].sort(newestFirst)); })
        .catch(() => { if (!stale) setError(true); });
    });
    return () => { stale = true; };
  }, [patientId]);

  if (!enabled || (!showEmpty && !error && !studies?.length)) return null;
  const body = (
    <>
      <h4 className="font-bold text-sm text-on-surface mb-2 flex items-center gap-2">
        <span aria-hidden="true" className="material-symbols-outlined text-primary text-lg">stacks</span>
        {t.vol_list_title}
        {studies?.length > 0 && <span className="text-[11px] font-bold px-2 py-0.5 rounded-full bg-primary/10 text-primary">{studies.length}</span>}
      </h4>
      {error ? (
        <p role="alert" className="text-xs font-semibold text-error bg-error/10 rounded-xl px-3 py-2">{t.vol_list_error}</p>
      ) : studies === null ? (
        <p className="text-xs text-on-surface-variant p-3">{t.vol_list_loading}</p>
      ) : studies.length === 0 ? (
        <p className="text-xs text-on-surface-variant italic p-3 bg-surface-container-low rounded-xl">{t.vol_list_empty}</p>
      ) : (
        <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
          {studies.map((study) => <StudyRow key={study.study_id} study={study} onOpen={onOpenStudy} t={t} />)}
        </div>
      )}
    </>
  );
  return framed
    ? <div className="bg-surface-container-lowest rounded-3xl p-5 shadow-sm border border-outline-variant/20">{body}</div>
    : <div>{body}</div>;
}

// All studies of the clinic's patients, for the archive. There is no "all studies" endpoint in the contract,
// so each patient's list is asked for, a few at a time.
export function ArchiveStudies({ patients, onOpenStudy, searchTerm = '', lang = 'uz' }) {
  const t = translations[lang] || translations.uz;
  const [enabled, setEnabled] = useState(false);
  const [rows, setRows] = useState(null);
  const [error, setError] = useState(false);
  const ids = patients.map((p) => p.id).join('|');

  useEffect(() => {
    let stale = false;
    setError(false);
    getStudiesStatus().then(async (status) => {
      if (stale) return;
      setEnabled(status.enabled);
      if (!status.enabled) return;
      const queue = [...patients];
      const found = [];
      let failed = false;
      const worker = async () => {
        while (queue.length && !stale) {
          const patient = queue.shift();
          try {
            const list = await fetchStudies(patient.id);
            list.forEach((study) => found.push({ ...study, patient_name: patient.name }));
          } catch {
            failed = true;
          }
        }
      };
      await Promise.all(Array.from({ length: 6 }, worker));
      if (stale) return;
      setRows(found.sort(newestFirst));
      setError(failed);
    });
    return () => { stale = true; };
  }, [ids]); // eslint-disable-line react-hooks/exhaustive-deps -- the ids say when the list changed

  if (!enabled) return null;
  const query = searchTerm.trim().toLowerCase();
  const shown = (rows || []).filter((s) => !query || [
    s.study_id, s.patient_name, s.patient_id, s.description, s.body_part, modalityName(s.modality, t),
  ].some((value) => value?.toLowerCase().includes(query)));

  return (
    <div className="bg-surface-container-lowest rounded-3xl shadow-xl overflow-hidden border border-outline-variant/30">
      <div className="p-5 border-b border-outline-variant/30 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="font-geist text-lg font-bold text-primary flex items-center gap-2">
            <span aria-hidden="true" className="material-symbols-outlined">stacks</span>
            {t.vol_archive_title}
          </h3>
          <p className="text-xs text-on-surface-variant mt-0.5">{t.vol_archive_subtitle}</p>
        </div>
        {rows && <span className="bg-primary/10 text-primary text-xs font-bold px-3 py-1 rounded-full border border-primary/20">{t.vol_count(rows.length)}</span>}
      </div>
      {error && <p role="alert" className="m-4 text-xs font-semibold text-error bg-error/10 rounded-xl px-4 py-2">{t.vol_list_error}</p>}
      <div className="overflow-x-auto w-0 min-w-full">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="bg-surface-container-low text-xs font-bold text-on-surface-variant uppercase tracking-wider border-b border-outline-variant/50">
              <th className="p-4">{t.table_date}</th>
              <th className="p-4">{t.vol_modality_label}</th>
              <th className="p-4">{t.table_patient}</th>
              <th className="p-4">{t.vol_description}</th>
              <th className="p-4">{t.vol_slices}</th>
              <th className="p-4 text-right">{t.table_actions}</th>
            </tr>
          </thead>
          <tbody className="text-sm divide-y divide-outline-variant/20">
            {rows === null ? (
              <tr><td colSpan="6" className="p-8 text-center text-on-surface-variant font-medium">{t.vol_list_loading}</td></tr>
            ) : shown.length === 0 ? (
              <tr><td colSpan="6" className="p-8 text-center text-on-surface-variant font-medium">{t.vol_list_empty}</td></tr>
            ) : shown.map((study) => (
              <tr key={study.study_id} className="hover:bg-surface-container-low transition-colors">
                <td className="p-4 font-semibold text-xs text-on-surface whitespace-nowrap">{studyDate(study.created_at)}</td>
                <td className="p-4">
                  <div className="flex items-center gap-2">
                    <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold ${study.modality === 'CT' ? 'bg-primary/10 text-primary' : 'bg-secondary/10 text-secondary'}`}>
                      {modalityName(study.modality, t)}
                    </span>
                    <span className="text-[10px] font-bold text-amber-700 bg-amber-100 border border-amber-300 px-1.5 py-0.5 rounded-md">{t.vol_exp_tag}</span>
                  </div>
                </td>
                <td className="p-4">
                  <div className="font-bold text-on-surface">{study.patient_name}</div>
                  <div className="text-xs text-on-surface-variant font-mono">{study.patient_id}</div>
                </td>
                <td className="p-4 text-xs text-on-surface">{study.description || study.body_part || '—'}</td>
                <td className="p-4 font-bold text-secondary">{study.n_slices}</td>
                <td className="p-4 text-right">
                  <button
                    type="button"
                    onClick={() => onOpenStudy(study)}
                    title={t.btn_open_study}
                    aria-label={`${t.btn_open_study}: ${study.patient_name || study.patient_id}`}
                    className="p-2 bg-surface-container-high hover:bg-surface-container-highest text-on-surface rounded-xl text-xs font-bold transition-all cursor-pointer"
                  >
                    <span aria-hidden="true" className="material-symbols-outlined text-base">open_in_new</span>
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
