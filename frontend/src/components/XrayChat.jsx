import React, { useEffect, useRef, useState } from 'react';
import { translations, getPathologyTranslation } from '../i18n';
import { apiStream, remoteAccepted } from '../api';
import RemoteConsent from './RemoteConsent';

// Questions about the X-ray on screen. The model looks at the image; the classifier then checks the answer.
// The parent gives it a key per scan, so a new scan starts a new conversation.

const SHOWN = 3; // a long list under every answer would teach doctors to ignore the warnings

export function Check({ check, lang, t }) {
  const name = (f) => `${getPathologyTranslation(f.label, lang)} (${f.score.toFixed(2)})`;
  const conflicts = check.flags.filter((f) => f.kind !== 'not_mentioned');
  const silent = check.flags.filter((f) => f.kind === 'not_mentioned');
  return (
    <div className="mt-2 space-y-1.5 text-[11px]">
      {conflicts.length > 0 && (
        <div className="rounded-xl bg-red-50 border border-red-300 text-red-900 p-2 space-y-0.5">
          <p className="font-bold">{t.xchat_conflict}</p>
          {conflicts.map((f) => (
            <p key={f.label}>{t[`xchat_${f.kind}`]} {name(f)}</p>
          ))}
        </div>
      )}
      {silent.length > 0 && (
        <div className="rounded-xl bg-amber-50 border border-amber-300 text-amber-900 p-2">
          {t.xchat_not_mentioned} {silent.slice(0, SHOWN).map(name).join(', ')}
          {silent.length > SHOWN && (
            <details>
              <summary className="cursor-pointer underline">+{silent.length - SHOWN}</summary>
              {silent.slice(SHOWN).map(name).join(', ')}
            </details>
          )}
        </div>
      )}
      {check.status === 'not_checked' && <p className="text-on-surface-variant">{t.xchat_not_checked}</p>}
      {check.status === 'no_conflict' && <p className="text-on-surface-variant">{t.xchat_no_conflict}</p>}
    </div>
  );
}

// P(yes) against a cut-off measured on public X-rays: a second reading by the same model, not a second opinion.
function YesNo({ result, lang, t }) {
  const percent = (share) => Math.round(share * 100);
  const differs = result.answer_says && result.answer_says !== result.says;
  return (
    <div className={`mt-2 rounded-xl border p-2 text-[11px] space-y-0.5 ${differs ? 'bg-red-50 border-red-300 text-red-900' : 'bg-surface-container-low border-outline-variant/40'}`}>
      <p className="font-bold">
        {t.xchat_tuned} {getPathologyTranslation(result.finding, lang)}: {result.says === 'yes' ? t.xchat_yes : t.xchat_no}
      </p>
      {differs && <p className="font-semibold">{t.xchat_tuned_differs}</p>}
      <details>
        <summary className="cursor-pointer">{t.xchat_tuned_note.replace('{n}', result.n)}</summary>
        {t.xchat_tuned_measured
          .replace('{sensitivity}', percent(result.sensitivity))
          .replace('{specificity}', percent(result.specificity))}{' '}
        {t.xchat_tuned_score.replace('{p}', result.p_yes.toFixed(4)).replace('{cutoff}', result.cutoff.toFixed(4))}
      </details>
    </div>
  );
}

// Group chips; the open group's questions float over the end of the conversation instead of pushing it away.
export function ReadyQuestions({ groups, questions, disabled, canAsk, onPick, lang, t }) {
  const [open, setOpen] = useState(null);
  const chips = useRef(null);
  const group = disabled ? null : groups.find((g) => g.id === open);
  const close = (e) => {
    if (e.key !== 'Escape' || !group) return;
    chips.current.querySelector('[aria-expanded="true"]')?.focus();
    setOpen(null);
  };
  return (
    <div className="relative" onKeyDown={close}>
      <div ref={chips} role="group" aria-label={t.xchat_questions} className="flex flex-wrap gap-1">
        {groups.map((g) => (
          <button
            key={g.id}
            type="button"
            disabled={disabled}
            aria-expanded={group?.id === g.id}
            onClick={() => setOpen(open === g.id ? null : g.id)}
            className={`text-[11px] font-medium px-2 py-1 rounded-full border border-outline-variant/30 disabled:opacity-50 cursor-pointer ${group?.id === g.id ? 'bg-primary text-white' : 'bg-white hover:bg-primary/10'}`}
          >
            {g.name[lang] || g.name.en}
          </button>
        ))}
      </div>
      {group && (
        <div className="absolute bottom-full inset-x-0 mb-2 rounded-2xl bg-white border border-outline-variant/40 shadow-lg p-1.5">
          {questions.filter((q) => q.group === group.id).map((q) => (
            <button
              key={q.id}
              type="button"
              disabled={!canAsk}
              onClick={() => { setOpen(null); onPick(q); }}
              className="block w-full text-left text-xs px-2.5 py-2 rounded-xl hover:bg-primary/10 disabled:opacity-50 cursor-pointer"
            >
              {q.text[lang] || q.text.en}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export function ModelOff({ status, onRefresh, t, title }) {
  const [checking, setChecking] = useState(false);
  return (
    <div className="rounded-2xl bg-amber-50 border border-amber-300 text-amber-900 p-3 text-xs space-y-1.5">
      <p className="font-bold">{title || t.xchat_off}</p>
      <p>{status.remote ? t.xchat_off_remote : t.xchat_off_local}</p>
      <button
        type="button"
        disabled={checking}
        onClick={() => { setChecking(true); onRefresh().finally(() => setChecking(false)); }}
        className="px-3 py-1.5 rounded-full bg-amber-700 text-white font-semibold disabled:opacity-50 cursor-pointer"
      >
        {t.xchat_retry}
      </button>
      {status.reason && (
        <details>
          <summary className="cursor-pointer underline">{t.xchat_details}</summary>
          <p className="break-words">{status.reason}</p>
        </details>
      )}
    </div>
  );
}

function Answer({ turn, lang, t }) {
  const [original, setOriginal] = useState(false);
  const text = turn.translation && !original ? turn.translation : turn.answer;
  return (
    <div className="max-w-[92%] bg-white rounded-2xl rounded-tl-sm border border-outline-variant/30 shadow-sm p-3.5 text-xs leading-relaxed">
      {!text && turn.state === 'busy' && <p className="text-on-surface-variant animate-pulse">{t.xchat_looking}</p>}
      {turn.untested && <p className="mb-1 font-semibold text-amber-800">{t.xchat_untested}</p>}
      <p className="whitespace-pre-wrap">{text}</p>
      {turn.translation && (
        <button type="button" onClick={() => setOriginal(!original)} className="mt-1 text-[10px] text-primary underline cursor-pointer">
          {original ? t.xchat_show_translation : t.xchat_show_original}
        </button>
      )}
      {turn.repeats && <p className="mt-1 font-semibold text-amber-800">{t.xchat_repeats}</p>}
      {turn.state === 'stopped' && <p className="mt-1 font-semibold text-amber-800">{t.xchat_stopped}</p>}
      {turn.state === 'error' && <p className="mt-1 font-semibold text-red-700">{t.xchat_error} {turn.error}</p>}
      {turn.yesNo && <YesNo result={turn.yesNo} lang={lang} t={t} />}
      {turn.check
        ? <Check check={turn.check} lang={lang} t={t} />
        : turn.state !== 'busy' && turn.answer && <p className="mt-1 text-[11px] text-on-surface-variant">{t.xchat_not_checked}</p>}
    </div>
  );
}

export default function XrayChat({ patientId, scanId, hasPrevious, status, onRefresh, lang }) {
  const t = translations[lang] || translations.uz;
  const [turns, setTurns] = useState([]);
  const [input, setInput] = useState('');
  const [compare, setCompare] = useState(false);
  const [accepted, setAccepted] = useState(remoteAccepted());
  const request = useRef(null);
  const thread = useRef(null);
  const busy = turns.at(-1)?.state === 'busy';

  useEffect(() => () => request.current?.abort(), []); // leaving the scan stops the model
  // Scroll the conversation only: scrollIntoView would also move the page away from the X-ray.
  useEffect(() => { if (thread.current) thread.current.scrollTop = thread.current.scrollHeight; }, [turns, status]);

  // A ready-made question is shown in the language of the page; the server gives the model its English text.
  const shown = (turn) => {
    const ready = status?.questions.find((q) => q.id === turn.questionId);
    return ready ? ready.text[lang] || ready.text.en : turn.question;
  };
  // "Your last answer" must be the one on screen, so a failed or stopped answer offers no follow-up.
  const canFollowUp = Boolean(turns.findLast((turn) => turn.state !== 'busy')?.check);

  const ask = async (question, ready = null) => {
    if (!question.trim() || busy) return;
    const withPrevious = compare || ready?.group === 'compare';
    setCompare(withPrevious);
    const update = (change) => setTurns((all) => [...all.slice(0, -1), { ...all.at(-1), ...change(all.at(-1)) }]);
    // The model is shown its own English answers again. An answer with no check was cut off, so it is left out.
    const history = turns.filter((turn) => turn.check).flatMap((turn) => [
      { role: 'user', text: turn.question, question_id: turn.questionId }, { role: 'assistant', text: turn.answer },
    ]);
    setTurns((all) => [...all, { question, questionId: ready?.id, answer: '', translation: '', yesNo: null, check: null, state: 'busy' }]);
    if (!ready) setInput('');
    const controller = new AbortController();
    request.current = controller;
    try {
      let finished = false;
      await apiStream('/api/xray-chat', {
        patient_id: patientId, scan_id: scanId, lang, compare: withPrevious, remote_ok: accepted,
        history: [...history, { role: 'user', text: question, question_id: ready?.id }],
      }, (event) => {
        if (event.type === 'text') update((turn) => ({ answer: turn.answer + event.text }));
        else if (event.type === 'translation') update((turn) => ({ translation: turn.translation + event.text }));
        else if (event.type === 'repeats') update(() => ({ repeats: true }));
        else if (event.type === 'untested_language') update(() => ({ untested: true }));
        else if (event.type === 'yes_no') update(() => ({ yesNo: event }));
        else if (event.type === 'check') update(() => ({ check: event }));
        else if (event.type === 'error') throw new Error(event.message);
        else if (event.type === 'done') finished = true;
      }, controller.signal);
      if (!finished) throw new Error(t.xchat_cut_off);
      update(() => ({ state: 'done' }));
    } catch (err) {
      // After an error the translation may stop halfway, so fall back to the complete English answer.
      update((turn) => ({
        state: controller.signal.aborted ? 'stopped' : 'error', error: err.message,
        translation: '', answer: turn.answer,
      }));
      if (!controller.signal.aborted) onRefresh(); // if the model has gone away, say what to do about it
    }
  };

  if (!status) return <p className="flex-1 p-4 text-xs text-on-surface-variant">...</p>;
  if (!scanId) return <p className="flex-1 p-4 text-xs text-on-surface-variant">{t.xchat_no_scan}</p>;
  const groups = status.question_groups.filter((g) => (
    g.id === 'compare' ? hasPrevious : g.id === 'followup' ? canFollowUp : true
  ));
  const readyQuestions = (
    <ReadyQuestions
      groups={groups}
      questions={status.questions}
      disabled={busy}
      canAsk={status.available}
      onPick={(q) => { thread.current?.focus(); ask(q.text[lang] || q.text.en, q); }}
      lang={lang}
      t={t}
    />
  );
  return (
    <>
      <div ref={thread} tabIndex={0} aria-label={t.xchat_tab_xray} role="region" className="flex-1 min-h-0 p-4 overflow-y-auto space-y-4 bg-surface-container-low/30 scrollbar-thin">
        <p className="text-[11px] text-on-surface-variant">{t.xchat_intro}</p>
        {status.available && !status.languages.includes(lang) && <p className="text-[11px] font-semibold text-amber-800">{t.xchat_english_only}</p>}
        {status.available && !status.check_available && <p className="text-[11px] font-semibold text-amber-800">{t.xchat_check_off}</p>}
        {turns.map((turn, i) => (
          <div key={i} className="space-y-2">
            <p className="ml-auto w-fit max-w-[85%] bg-primary text-white rounded-2xl rounded-tr-sm p-3 text-xs whitespace-pre-wrap">{shown(turn)}</p>
            <Answer turn={turn} lang={lang} t={t} />
          </div>
        ))}
      </div>

      <div className="p-3 bg-surface-container-low border-t border-outline-variant/30 flex flex-col gap-2">
        {!status.available ? (
          <>
            {readyQuestions}
            <ModelOff status={status} onRefresh={onRefresh} t={t} />
          </>
        ) : status.remote && !accepted ? (
          <RemoteConsent lang={lang} onAccept={() => setAccepted(true)} />
        ) : (
          <>
            {readyQuestions}
            {hasPrevious && (
              <label className="flex items-center gap-1.5 text-[11px] text-on-surface-variant">
                <input type="checkbox" checked={compare} disabled={busy} onChange={(e) => setCompare(e.target.checked)} />
                {t.xchat_compare}
              </label>
            )}
            <form onSubmit={(e) => { e.preventDefault(); ask(input); }} className="flex items-center gap-2">
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                maxLength={4000}
                aria-label={t.xchat_placeholder}
                placeholder={t.xchat_placeholder}
                className="flex-1 min-w-0 bg-white border border-outline-variant/40 rounded-full py-2.5 px-4 text-xs focus:outline-none focus:ring-1 focus:ring-primary/40"
              />
              {busy ? (
                <button type="button" onClick={() => request.current?.abort()} aria-label={t.xchat_stop} title={t.xchat_stop} className="w-9 h-9 shrink-0 bg-red-700 text-white rounded-full flex items-center justify-center cursor-pointer">
                  <span className="material-symbols-outlined text-[16px]">stop</span>
                </button>
              ) : (
                <button type="submit" disabled={!input.trim()} aria-label={t.xchat_send} title={t.xchat_send} className="w-9 h-9 shrink-0 bg-primary text-white rounded-full flex items-center justify-center disabled:opacity-50 cursor-pointer">
                  <span className="material-symbols-outlined text-[16px]">send</span>
                </button>
              )}
            </form>
          </>
        )}
      </div>
    </>
  );
}
