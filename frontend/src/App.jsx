import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import DashboardView from './components/DashboardView';
import ResultView from './components/ResultView';
import ArchiveView from './components/ArchiveView';
import GuideView from './components/GuideView';
import PatientsView from './components/PatientsView';
import PricingView from './components/PricingView';
import LoginView from './components/LoginView';
import StatsView from './components/StatsView';
import DraftView from './components/DraftView';
import StudyView from './components/StudyView';
import PasswordDialog from './components/PasswordDialog';
import { apiFetch, getToken, clearToken } from './api';
import { translations } from './i18n';

const LANG_KEY = 'avicenna_lang';

export default function App() {
  const [activeTab, setActiveTab] = useState('asosiy');
  const [currentPatient, setCurrentPatient] = useState(null);
  const [currentStudy, setCurrentStudy] = useState(null); // a CT/MRI study on the main page (experimental)
  const [patients, setPatients] = useState([]);
  const [lang, setLang] = useState(() => {
    const saved = localStorage.getItem(LANG_KEY);
    return translations[saved] ? saved : 'uz';
  });
  const [menuOpen, setMenuOpen] = useState(false); // sidebar drawer on small screens
  const [sessionExpired, setSessionExpired] = useState(false);
  const [passwordOpen, setPasswordOpen] = useState(false);
  const t = translations[lang];
  const [currentUser, setCurrentUser] = useState(null);
  const [authReady, setAuthReady] = useState(false); // prevents flash

  // Remember the language, and tell the browser about it (screen readers, hyphenation, api.js messages)
  useEffect(() => {
    localStorage.setItem(LANG_KEY, lang);
    document.documentElement.lang = lang;
    document.title = translations[lang].page_title;
  }, [lang]);

  // A new page starts at its top, not where the previous one was scrolled to
  // (braces: newer browsers return a promise from scrollTo, which React would take for a cleanup function)
  useEffect(() => { window.scrollTo(0, 0); }, [activeTab, currentPatient?.id, currentStudy?.study_id]);

  // Restore session from the stored login token on mount
  useEffect(() => {
    if (getToken()) {
      apiFetch('/api/auth/me')
        .then((res) => (res.ok ? res.json() : null))
        .then((userData) => {
          if (userData) setCurrentUser(userData);
          setAuthReady(true);
        })
        .catch(() => setAuthReady(true));
    } else {
      setAuthReady(true);
    }
  }, []);

  // Fetch patient history when user is logged in
  useEffect(() => {
    if (currentUser) fetchHistory();
  }, [currentUser]);

  const fetchHistory = async () => {
    try {
      const res = await apiFetch('/api/history');
      if (res.ok) {
        const data = await res.json();
        setPatients(data);
      }
    } catch (e) {
      console.error('Bemorlar tarixini yuklashda xatolik:', e);
    }
  };

  const handleLoginSuccess = (user) => {
    setSessionExpired(false);
    setCurrentUser(user);
  };

  const handleLogout = () => {
    apiFetch('/api/auth/logout', { method: 'POST' }).catch(() => {});
    clearToken();
    setPasswordOpen(false);
    setCurrentUser(null);
    setCurrentPatient(null);
    setCurrentStudy(null);
    setPatients([]);
    setActiveTab('asosiy');
  };

  // The server ends the session (expired / logged out elsewhere): return to the login screen
  useEffect(() => {
    const onExpired = () => {
      setSessionExpired(true);
      setPasswordOpen(false);
      setCurrentUser(null);
      setCurrentPatient(null);
      setCurrentStudy(null);
      setPatients([]);
    };
    window.addEventListener('avicenna:logout', onExpired);
    return () => window.removeEventListener('avicenna:logout', onExpired);
  }, []);

  const handleUploadSuccess = (patient) => {
    if (!getToken()) return; // logged out while the X-ray was being analyzed
    setCurrentPatient(patient);
    // A follow-up scan returns an existing patient: replace it rather than listing it twice
    setPatients((prev) => [patient, ...prev.filter((p) => p.id !== patient.id)]);
    setActiveTab('asosiy');
  };

  const handleSelectPatient = (patient) => {
    setCurrentStudy(null);
    setCurrentPatient(patient);
    setActiveTab('asosiy');
  };

  // CT/MRI: a new study may also have made a new patient, so the patient list is fetched again
  const handleStudyUploaded = (study) => {
    if (!getToken()) return; // logged out while the study was being read
    setCurrentStudy(study);
    setActiveTab('asosiy');
    fetchHistory();
  };

  const handleOpenStudy = (study) => {
    setCurrentStudy(study);
    setActiveTab('asosiy');
  };

  // Leaving a study goes to its patient's page when the patient is known, otherwise to the dashboard
  const handleCloseStudy = (patient) => {
    setCurrentStudy(null);
    setCurrentPatient(patient || null);
    if (patient) setPatients((prev) => prev.map((p) => (p.id === patient.id ? patient : p)));
  };

  const handleApproveSuccess = (updatedPatient) => {
    setCurrentPatient(updatedPatient);
    setPatients((prev) =>
      prev.map((pat) => (pat.id === updatedPatient.id ? updatedPatient : pat))
    );
  };

  const handleNewAnalysis = () => {
    setCurrentStudy(null);
    setCurrentPatient(null);
    setActiveTab('asosiy');
  };

  const handleRegisterNewPatient = (newPatient) => {
    setPatients((prev) => [newPatient, ...prev]);
  };

  // Prevent flash while restoring session
  if (!authReady) {
    return (
      <div className="min-h-screen bg-[#0f172a] flex items-center justify-center">
        <span className="w-8 h-8 border-4 border-teal-400/30 border-t-teal-400 rounded-full animate-spin" />
      </div>
    );
  }

  // If not logged in — show auth screen
  if (!currentUser) {
    return <LoginView onLoginSuccess={handleLoginSuccess} lang={lang} setLang={setLang} expired={sessionExpired} />;
  }

  return (
    <div className="bg-surface font-sans text-on-surface flex min-h-screen">
      {/* Global Navigation Sidebar */}
      <Sidebar
        activeTab={activeTab}
        setActiveTab={(tab) => { setActiveTab(tab); setMenuOpen(false); }}
        open={menuOpen}
        onClose={() => setMenuOpen(false)}
        lang={lang}
      />

      {/* Main App Frame */}
      <div className="flex-1 min-w-0 lg:pl-[280px] min-h-screen flex flex-col">
        {/* Sticky Header */}
        <Header
          onOpenMenu={() => setMenuOpen(true)}
          onNewAnalysis={handleNewAnalysis}
          lang={lang}
          setLang={setLang}
          currentUser={currentUser}
          onChangePassword={() => setPasswordOpen(true)}
          onLogout={handleLogout}
        />

        {/* Body Router Content */}
        <main className="flex-1 min-w-0 mt-20 p-4 sm:p-6 flex flex-col">
          {currentUser.default_password && (
            <div role="alert" className="mb-4 bg-error/10 border border-error/30 rounded-2xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
              <span className="text-xs font-semibold text-on-surface">{t.pw_default}</span>
              <button
                type="button"
                onClick={() => setPasswordOpen(true)}
                className="px-4 py-2 bg-primary text-white rounded-xl text-xs font-bold hover:bg-primary-container cursor-pointer"
              >
                {t.pw_title}
              </button>
            </div>
          )}
          {activeTab === 'asosiy' ? (
            currentStudy ? (
              <StudyView
                key={currentStudy.study_id}
                study={currentStudy}
                onBack={handleCloseStudy}
                lang={lang}
              />
            ) : currentPatient ? (
              <ResultView
                patient={currentPatient}
                onApproveSuccess={handleApproveSuccess}
                onOpenStudy={handleOpenStudy}
                lang={lang}
              />
            ) : (
              <DashboardView
                onUploadSuccess={handleUploadSuccess}
                onStudyUploaded={handleStudyUploaded}
                currentUser={currentUser}
                lang={lang}
              />
            )
          ) : activeTab === 'qoralama' ? (
            <DraftView lang={lang} />
          ) : activeTab === 'bemorlar' ? (
            <PatientsView
              patients={patients}
              onSelectPatient={handleSelectPatient}
              onRegisterNewPatient={handleRegisterNewPatient}
              onOpenStudy={handleOpenStudy}
              lang={lang}
            />
          ) : activeTab === 'statistika' ? (
            <StatsView lang={lang} />
          ) : activeTab === 'tariflar' ? (
            <PricingView
              currentUser={currentUser}
              setCurrentUser={setCurrentUser}
              lang={lang}
            />
          ) : activeTab === "yo'riqnoma" ? (
            <GuideView lang={lang} />
          ) : (
            <ArchiveView
              onSelectPatient={handleSelectPatient}
              patients={patients}
              onOpenStudy={handleOpenStudy}
              lang={lang}
            />
          )}
        </main>

        {/* Safety Standard Footer */}
        <footer className="w-full bg-surface-container-low py-6 px-6 border-t border-outline-variant/20 mt-auto">
          <div className="flex items-center justify-center opacity-75">
            <span className="text-[11px] text-on-surface-variant font-medium text-center">
              {t.footer_note}
            </span>
          </div>
        </footer>
      </div>

      {passwordOpen && (
        <PasswordDialog
          lang={lang}
          onClose={() => setPasswordOpen(false)}
          onChanged={() => setCurrentUser((user) => ({ ...user, default_password: false }))}
        />
      )}
    </div>
  );
}
