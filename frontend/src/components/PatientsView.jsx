import React, { useState } from 'react';
import { translations, getPathologyTranslation } from '../i18n';
import { apiFetch, errorText } from '../api';
import { isCorrected } from './ResultView';
import { PatientStudies } from './StudyList';

const EMPTY_FORM = { name: '', age: '', gender: '', phone: '', medical_status: 'Nazoratda' };

export default function PatientsView({ patients, onSelectPatient, onRegisterNewPatient, onOpenStudy, lang = 'uz' }) {
  const t = translations[lang] || translations.uz;
  // The server stores Uzbek values ("Erkak", "Statsionar"...): show them in the interface language
  const sv = (value) => t.server_values[value] || value;
  const findingName = (scan) =>
    lang === 'uz' ? scan.diagnosis : sv(getPathologyTranslation(scan.diagnosis_eng || scan.diagnosis, lang));
  const isFlagged = (patient) => {
    const latest = patient.scans?.[0];
    return !!latest && (latest.diagnosis_eng || latest.diagnosis) !== 'Norma';
  };
  const [searchTerm, setSearchTerm] = useState('');
  const [statusFilter, setStatusFilter] = useState('barchasi');
  const [selectedPatientModal, setSelectedPatientModal] = useState(null);
  const [showAddModal, setShowAddModal] = useState(false);

  // New Patient Form state
  const [newPatientForm, setNewPatientForm] = useState(EMPTY_FORM);
  const [formError, setFormError] = useState('');
  const [saving, setSaving] = useState(false);

  // Always start empty: a half-typed form must not end up on the next patient
  const openAddModal = () => {
    setNewPatientForm(EMPTY_FORM);
    setFormError('');
    setShowAddModal(true);
  };

  const handleCreateSubmit = async (e) => {
    e.preventDefault();
    const name = newPatientForm.name.trim();
    const age = Number(newPatientForm.age);
    if (!name || newPatientForm.age === '' || !Number.isInteger(age) || age < 0 || age > 120) {
      setFormError(t.pt_invalid);
      return;
    }
    if (!newPatientForm.gender) return setFormError(t.up_need_gender);

    setFormError('');
    setSaving(true);
    try {
      const res = await apiFetch('/api/patients', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...newPatientForm, name, age, phone: newPatientForm.phone.trim() }),
      });
      if (!res.ok) {
        setFormError(await errorText(res, t));
        return;
      }
      const created = await res.json();
      if (onRegisterNewPatient) onRegisterNewPatient(created);
      setShowAddModal(false);
    } catch (err) {
      console.error("Yangi bemor registratsiyasida xatolik:", err);
      setFormError(t.pt_save_error);
    } finally {
      setSaving(false);
    }
  };

  // Filter patients
  const filteredPatients = patients.filter((patient) => {
    const query = searchTerm.trim().toLowerCase();
    const matchesSearch =
      patient.name?.toLowerCase().includes(query) ||
      patient.id?.toLowerCase().includes(query) ||
      patient.phone?.toLowerCase().includes(query);

    if (!matchesSearch) return false;

    if (statusFilter === 'nazoratda') return (patient.medical_status || 'Nazoratda') === 'Nazoratda';
    if (statusFilter === 'statsionar') return patient.medical_status === 'Statsionar';
    if (statusFilter === 'chiqarilgan') return patient.medical_status === 'Chiqarilgan';
    if (statusFilter === 'patologiya') return isFlagged(patient);
    return true;
  });

  return (
    <div className="flex-1 flex flex-col gap-6">
      {/* Header & New Patient Register Button */}
      {/* Page Title */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <h2 className="font-geist text-2xl font-bold text-on-surface">
            {t.patients_title}
          </h2>
          <p className="text-xs text-on-surface-variant mt-1">
            {t.patients_subtitle}
          </p>
        </div>

        <button
          onClick={openAddModal}
          className="px-5 py-2.5 bg-primary text-white rounded-full text-xs font-bold flex items-center gap-2 hover:bg-primary-container transition-all shadow-md cursor-pointer shrink-0"
        >
          <span aria-hidden="true" className="material-symbols-outlined text-[18px]">person_add</span>
          {t.btn_register_patient}
        </button>
      </div>

      {/* Controls Bar */}
      <div className="flex flex-col sm:flex-row items-center justify-between gap-4 bg-surface-container-lowest p-4 rounded-2xl border border-outline-variant/30">
        <div className="relative w-full sm:w-80">
          <span aria-hidden="true" className="material-symbols-outlined absolute left-3.5 top-1/2 -translate-y-1/2 text-on-surface-variant text-lg">
            search
          </span>
          <input
            type="text"
            placeholder={t.search_patients_placeholder}
            aria-label={t.search_patients_placeholder}
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-10 pr-4 py-2 bg-surface-container-low border border-outline-variant/50 rounded-xl text-xs font-medium focus:outline-none focus:border-primary text-on-surface placeholder:text-on-surface-variant/60"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto">
          <button
            onClick={() => setStatusFilter('barchasi')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              statusFilter === 'barchasi'
                ? 'bg-primary text-white shadow-sm'
                : 'bg-surface-container-high text-on-surface-variant hover:bg-surface-container-highest'
            }`}
          >
            {t.pt_filter_all} ({patients.length})
          </button>
          <button
            onClick={() => setStatusFilter('nazoratda')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              statusFilter === 'nazoratda'
                ? 'bg-amber-500 text-white shadow-sm'
                : 'bg-amber-500/10 text-amber-700 hover:bg-amber-500/20'
            }`}
          >
            {sv('Nazoratda')} ({patients.filter((p) => (p.medical_status || 'Nazoratda') === 'Nazoratda').length})
          </button>
          <button
            onClick={() => setStatusFilter('statsionar')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              statusFilter === 'statsionar'
                ? 'bg-error text-white shadow-sm'
                : 'bg-error/10 text-error hover:bg-error/20'
            }`}
          >
            {sv('Statsionar')} ({patients.filter((p) => p.medical_status === 'Statsionar').length})
          </button>
          <button
            onClick={() => setStatusFilter('chiqarilgan')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              statusFilter === 'chiqarilgan'
                ? 'bg-success text-white shadow-sm'
                : 'bg-success/10 text-success hover:bg-success/20'
            }`}
          >
            {sv('Chiqarilgan')} ({patients.filter((p) => p.medical_status === 'Chiqarilgan').length})
          </button>
          <button
            onClick={() => setStatusFilter('patologiya')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
              statusFilter === 'patologiya'
                ? 'bg-secondary text-white shadow-sm'
                : 'bg-secondary/10 text-secondary hover:bg-secondary/20'
            }`}
          >
            {t.pt_flagged} ({patients.filter(isFlagged).length})
          </button>
        </div>
      </div>

      {/* Patient Cards Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-5">
        {filteredPatients.length > 0 ? (
          filteredPatients.map((patient) => {
            const latestScan = patient.scans?.[0];
            const scanCount = patient.scans?.length || 0;
            const medStatus = patient.medical_status || 'Nazoratda';
            const flagged = isFlagged(patient);

            const initials = patient.name
              ? patient.name
                  .split(' ')
                  .map((n) => n[0])
                  .join('')
                  .toUpperCase()
                  .slice(0, 2)
              : 'BM';

            return (
              <div
                key={patient.id}
                className="bg-surface-container-lowest rounded-3xl p-6 border border-outline-variant/30 hover:border-primary/40 shadow-sm hover:shadow-xl transition-all duration-300 flex flex-col justify-between relative overflow-hidden"
              >
                {/* Header Band */}
                <div
                  className={`absolute top-0 right-0 left-0 h-1.5 ${
                    medStatus === 'Statsionar'
                      ? 'bg-error'
                      : flagged
                      ? 'bg-amber-500'
                      : latestScan
                      ? 'bg-success'
                      : 'bg-outline-variant'
                  }`}
                />

                {/* Patient Profile Details */}
                <div>
                  <div className="flex items-start justify-between gap-3 mb-4 pt-1">
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="w-12 h-12 shrink-0 rounded-2xl bg-primary/10 text-primary border border-primary/20 flex items-center justify-center font-geist font-bold text-base shadow-sm">
                        {initials}
                      </div>
                      <div className="min-w-0">
                        <h3 className="font-geist text-base font-bold text-on-surface break-words">
                          {patient.name}
                        </h3>
                        <div className="flex flex-wrap items-center gap-x-2 text-xs text-on-surface-variant font-medium mt-0.5 whitespace-nowrap">
                          <span className="font-mono text-primary font-bold">{patient.id}</span>
                          <span>{t.pt_years(patient.age)}</span>
                          <span>{sv(patient.gender)}</span>
                        </div>
                      </div>
                    </div>

                    <span
                      className={`px-2.5 py-1 shrink-0 rounded-full text-[11px] font-bold border ${
                        medStatus === 'Statsionar'
                          ? 'bg-error/15 border-error/30 text-error'
                          : medStatus === 'Chiqarilgan'
                          ? 'bg-success/15 border-success/30 text-success'
                          : 'bg-amber-500/15 border-amber-500/30 text-amber-700'
                      }`}
                    >
                      {sv(medStatus)}
                    </span>
                  </div>

                  {/* Medical Summary Details */}
                  <div className="bg-surface-container-low p-4 rounded-2xl border border-outline-variant/20 mb-4 space-y-2">
                    <div className="flex items-center justify-between gap-3 text-xs text-on-surface-variant">
                      <span className="font-semibold">{t.pt_last_finding}</span>
                      <span
                        className={`font-bold px-2 py-0.5 rounded-md text-[11px] ${
                          flagged
                            ? 'bg-error/10 text-error'
                            : latestScan
                            ? 'bg-success/10 text-success'
                            : 'bg-surface-container-high text-on-surface-variant'
                        }`}
                      >
                        {latestScan ? findingName(latestScan) : t.pt_not_analyzed}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-3 text-xs text-on-surface-variant">
                      <span className="font-semibold">{t.pt_phone}:</span>
                      <span className="font-mono font-medium text-on-surface">{patient.phone || '—'}</span>
                    </div>

                    <div className="flex items-center justify-between gap-3 text-xs text-on-surface-variant">
                      <span className="font-semibold">{t.pt_xrays}</span>
                      <span className="font-bold text-primary">{t.pt_scans(scanCount)}</span>
                    </div>
                  </div>
                </div>

                {/* Action Buttons */}
                <div className="pt-3 border-t border-outline-variant/20 flex items-center justify-between gap-2">
                  <button
                    onClick={() => setSelectedPatientModal(patient)}
                    className="flex-1 py-2 px-3 bg-surface-container-high hover:bg-surface-container-highest text-on-surface rounded-xl text-xs font-bold transition-all flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <span aria-hidden="true" className="material-symbols-outlined text-base">badge</span>
                    {t.pt_card}
                  </button>

                  <button
                    onClick={() => onSelectPatient(patient)}
                    className="flex-1 py-2 px-3 bg-primary text-white rounded-xl text-xs font-bold hover:bg-primary-container transition-all flex items-center justify-center gap-1 cursor-pointer shadow-sm"
                  >
                    <span>{t.pt_open_result}</span>
                    <span aria-hidden="true" className="material-symbols-outlined text-base">arrow_forward</span>
                  </button>
                </div>
              </div>
            );
          })
        ) : (
          <div className="col-span-full bg-surface-container-lowest rounded-3xl p-12 text-center border border-outline-variant/30">
            <span aria-hidden="true" className="material-symbols-outlined text-4xl text-on-surface-variant mb-2">
              group_off
            </span>
            <p className="font-semibold text-on-surface">{t.pt_none_found}</p>
          </div>
        )}
      </div>

      {/* Patient Profile Modal */}
      {selectedPatientModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="patient-card-title"
          onKeyDown={(e) => e.key === 'Escape' && setSelectedPatientModal(null)}
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div className="bg-surface-container-lowest rounded-3xl max-w-2xl w-full max-h-full p-6 border border-outline-variant/30 shadow-2xl overflow-y-auto animate-in fade-in zoom-in duration-200">
            <div className="flex items-center justify-between pb-4 border-b border-outline-variant/30">
              <div className="flex items-center gap-3">
                <div className="w-12 h-12 shrink-0 rounded-2xl bg-primary/10 text-primary border border-primary/20 flex items-center justify-center font-bold text-lg">
                  {selectedPatientModal.name
                    ? selectedPatientModal.name
                        .split(' ')
                        .map((n) => n[0])
                        .join('')
                        .toUpperCase()
                        .slice(0, 2)
                    : 'BM'}
                </div>
                <div>
                  <h3 id="patient-card-title" className="font-geist text-xl font-bold text-on-surface break-words">
                    {selectedPatientModal.name}
                  </h3>
                  <p className="text-xs text-on-surface-variant font-mono">
                    ID: {selectedPatientModal.id} • {t.pt_registered}: {selectedPatientModal.created_at || '—'}
                  </p>
                </div>
              </div>
              <button
                autoFocus
                aria-label={t.pt_close}
                onClick={() => setSelectedPatientModal(null)}
                className="p-2 hover:bg-surface-container-high rounded-full transition-colors cursor-pointer"
              >
                <span aria-hidden="true" className="material-symbols-outlined">close</span>
              </button>
            </div>

            <div className="py-4 space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 bg-surface-container-low p-4 rounded-2xl border border-outline-variant/20">
                <div>
                  <div className="text-[11px] text-on-surface-variant font-medium">{t.label_age}</div>
                  <div className="font-bold text-sm text-on-surface">{selectedPatientModal.age}</div>
                </div>
                <div>
                  <div className="text-[11px] text-on-surface-variant font-medium">{t.label_gender}</div>
                  <div className="font-bold text-sm text-on-surface">{sv(selectedPatientModal.gender)}</div>
                </div>
                <div>
                  <div className="text-[11px] text-on-surface-variant font-medium">{t.pt_phone}</div>
                  <div className="font-bold text-xs font-mono whitespace-nowrap leading-5 text-on-surface">{selectedPatientModal.phone || '—'}</div>
                </div>
                <div>
                  <div className="text-[11px] text-on-surface-variant font-medium">{t.pt_clinical_status}</div>
                  <div className="font-bold text-sm text-primary">{sv(selectedPatientModal.medical_status || 'Nazoratda')}</div>
                </div>
              </div>

              <div>
                <h4 className="font-bold text-sm text-on-surface mb-2 flex items-center gap-2">
                  <span aria-hidden="true" className="material-symbols-outlined text-primary text-lg">history</span>
                  {t.pt_history}
                </h4>

                <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
                  {selectedPatientModal.scans && selectedPatientModal.scans.length > 0 ? (
                    selectedPatientModal.scans.map((scan, idx) => (
                      <div
                        key={scan.scan_id || idx}
                        className="p-3 bg-surface-container-low rounded-xl border border-outline-variant/20 flex items-center justify-between text-xs"
                      >
                        <div>
                          <div className="font-bold text-on-surface">{findingName(scan)}{!isCorrected(scan) && ` (${scan.probability}%)`}</div>
                          <div className="text-on-surface-variant text-[11px]">{scan.timestamp}</div>
                        </div>
                        <span className={`px-2 py-1 rounded-md font-bold text-[11px] ${
                          scan.status === 'Tasdiqlangan' ? 'bg-success/15 text-success' : 'bg-amber-500/15 text-amber-700'
                        }`}>
                          {sv(scan.status || "Ko'rik kutilmoqda")}
                        </span>
                      </div>
                    ))
                  ) : (
                    <p className="text-xs text-on-surface-variant italic p-3 bg-surface-container-low rounded-xl">
                      {t.pt_no_scans}
                    </p>
                  )}
                </div>
              </div>

              {/* CT/MRI studies (experimental); nothing while CT/MRI is switched off */}
              {onOpenStudy && (
                <PatientStudies
                  patientId={selectedPatientModal.id}
                  onOpenStudy={(study) => { setSelectedPatientModal(null); onOpenStudy(study); }}
                  lang={lang}
                  showEmpty
                  framed={false}
                />
              )}
            </div>

            <div className="pt-4 border-t border-outline-variant/30 flex items-center justify-end gap-3">
              <button
                onClick={() => setSelectedPatientModal(null)}
                className="px-4 py-2 bg-surface-container-high text-on-surface rounded-xl text-xs font-bold hover:bg-surface-container-highest cursor-pointer"
              >
                {t.pt_close}
              </button>
              <button
                onClick={() => {
                  onSelectPatient(selectedPatientModal);
                  setSelectedPatientModal(null);
                }}
                className="px-5 py-2 bg-primary text-white rounded-xl text-xs font-bold hover:bg-primary-container shadow-md cursor-pointer"
              >
                {t.pt_open_result}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Add New Patient Modal */}
      {showAddModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="add-patient-title"
          onKeyDown={(e) => e.key === 'Escape' && setShowAddModal(false)}
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div className="bg-surface-container-lowest rounded-3xl max-w-md w-full max-h-full overflow-y-auto p-6 border border-outline-variant/30 shadow-2xl animate-in fade-in zoom-in duration-200">
            <div className="flex items-center justify-between pb-3 border-b border-outline-variant/30 mb-4">
              <h3 id="add-patient-title" className="font-geist text-lg font-bold text-primary flex items-center gap-2">
                <span aria-hidden="true" className="material-symbols-outlined">person_add</span>
                {t.modal_register_title}
              </h3>
              <button
                aria-label={t.pt_close}
                onClick={() => setShowAddModal(false)}
                className="p-1.5 hover:bg-surface-container-high rounded-full transition-colors cursor-pointer"
              >
                <span aria-hidden="true" className="material-symbols-outlined text-lg">close</span>
              </button>
            </div>

            <form onSubmit={handleCreateSubmit} className="space-y-4 text-xs">
              <div>
                <label htmlFor="new-patient-name" className="block font-bold text-on-surface mb-1">{t.pt_full_name}</label>
                <input
                  type="text"
                  required
                  autoFocus
                  placeholder={t.pt_full_name_example}
                  id="new-patient-name"
                  value={newPatientForm.name}
                  onChange={(e) => setNewPatientForm({ ...newPatientForm, name: e.target.value })}
                  className="w-full p-2.5 bg-surface-container-low border border-outline-variant/50 rounded-xl text-sm focus:outline-none focus:border-primary text-on-surface"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label htmlFor="new-patient-age" className="block font-bold text-on-surface mb-1">{t.label_age}</label>
                  <input
                    type="number"
                    required
                    min="0"
                    max="120"
                    step="1"
                    placeholder="35"
                    id="new-patient-age"
                  value={newPatientForm.age}
                    onChange={(e) => setNewPatientForm({ ...newPatientForm, age: e.target.value })}
                    className="w-full p-2.5 bg-surface-container-low border border-outline-variant/50 rounded-xl text-sm focus:outline-none focus:border-primary text-on-surface"
                  />
                </div>

                <div>
                  <label htmlFor="new-patient-gender" className="block font-bold text-on-surface mb-1">{t.label_gender}</label>
                  <select
                    required
                    id="new-patient-gender"
                  value={newPatientForm.gender}
                    onChange={(e) => setNewPatientForm({ ...newPatientForm, gender: e.target.value })}
                    className="w-full p-2.5 bg-surface-container-low border border-outline-variant/50 rounded-xl text-sm focus:outline-none focus:border-primary text-on-surface font-medium"
                  >
                    <option value="" disabled>{t.gender_choose}</option>
                    <option value="Erkak">{t.gender_male}</option>
                    <option value="Ayol">{t.gender_female}</option>
                  </select>
                </div>
              </div>

              <div>
                <label htmlFor="new-patient-phone" className="block font-bold text-on-surface mb-1">{t.pt_phone}</label>
                <input
                  type="text"
                  placeholder="+998 90 123-45-67"
                  id="new-patient-phone"
                  value={newPatientForm.phone}
                  onChange={(e) => setNewPatientForm({ ...newPatientForm, phone: e.target.value })}
                  className="w-full p-2.5 bg-surface-container-low border border-outline-variant/50 rounded-xl text-sm focus:outline-none focus:border-primary text-on-surface"
                />
              </div>

              <div>
                <label htmlFor="new-patient-medical_status" className="block font-bold text-on-surface mb-1">{t.pt_clinical_status}</label>
                <select
                  id="new-patient-medical_status"
                  value={newPatientForm.medical_status}
                  onChange={(e) => setNewPatientForm({ ...newPatientForm, medical_status: e.target.value })}
                  className="w-full p-2.5 bg-surface-container-low border border-outline-variant/50 rounded-xl text-sm focus:outline-none focus:border-primary text-on-surface font-medium"
                >
                  <option value="Nazoratda">{sv('Nazoratda')}</option>
                  <option value="Statsionar">{sv('Statsionar')}</option>
                  <option value="Chiqarilgan">{sv('Chiqarilgan')}</option>
                </select>
              </div>

              {formError && <p role="alert" className="text-error font-semibold">{formError}</p>}

              <div className="pt-3 border-t border-outline-variant/30 flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowAddModal(false)}
                  className="px-4 py-2 bg-surface-container-high text-on-surface rounded-xl font-bold hover:bg-surface-container-highest cursor-pointer"
                >
                  {t.btn_cancel}
                </button>
                <button
                  type="submit"
                  disabled={saving}
                  className="px-5 py-2 bg-primary text-white rounded-xl font-bold hover:bg-primary-container shadow-md cursor-pointer disabled:opacity-50"
                >
                  {t.pt_save}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
