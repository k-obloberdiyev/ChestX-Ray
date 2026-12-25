import React, { useEffect, useRef, useState } from 'react';
import { translations } from '../i18n';
import { apiStream, studyRemoteAccepted, acceptStudyRemote } from '../api';
import { SLICE_MENTION } from '../studies';
import RemoteConsent from './RemoteConsent';
import { Check, ModelOff, ReadyQuestions } from './XrayChat';

// Questions about a CT or MRI study (experimental). Works like XrayChat: the answer streams in, a translation
// may follow, a tuned yes/no may come with a ready-made question, and the doctor can stop it. Two differences:
// only the nodule and tumour questions are checked, by the detector (a `detector` event), and the server says which
// slices the model was shown, so the doctor can go to them.
// The parent gives it a key per study, so another study starts a new conversation.

const sameModality = (a, b) => (a === 'MRI' ? 'MR' : a) === (b === 'MRI' ? 'MR' : b);

// "slice 12" in an answer becomes a button that shows slice 12 (1-based, as the model was told).
function WithSliceLinks({ text, nSlices, onJump, t }) {
  const parts = [];
  let last = 0;
  for (const match of text.matchAll(SLICE_MENTION)) {
    const number = Number(match[2]);
    if (number < 1 || number > nSlices) continue;
    parts.push(text.slice(last, match.index));
    parts.push(
      <button
        key={match.index}
        type="button"
        onClick={() => onJump(number - 1)}
        title={`${t.schat_jump} ${number}`}
        className="text-primary font-semibold underline decoration-dotted cursor-pointer"
      >
        {match[0]}
      </button>,
    );
    last = match.index + match[0].length;
  }
  parts.push(text.slice(last));
  return parts;
}

function SeenSlices({ indices, current, onJump, t }) {
  return (
    <div className="mt-2 rounded-xl bg-surface-container-low border border-outline-variant/40 p-2">
      <p className="text-[10px] font-bold text-on-surface-variant mb-1">{t.schat_saw(indices.length)}</p>
      <div className="flex flex-wrap gap-1">
        {indices.map((i) => (
          <button
            key={i}
            type="button"
            aria-pressed={i === current}
            aria-label={`${t.schat_jump} ${i + 1}`}
            onClick={() => onJump(i)}
            className={`min-w-7 px-1.5 py-0.5 rounded-md text-[10px] font-mono font-bold border cursor-pointer ${
              i === current ? 'bg-primary text-white border-primary' : 'bg-white border-outline-variant/40 hover:bg-primary/10'
            }`}
          >
            {i + 1}
          </button>
        ))}
      </div>
    </div>
  );
}

// P(yes) against a cut-off measured on public studies: a second reading by the same model, not a second opinion.
// Looks like XrayChat's; named by the question, as CT/MRI findings have no translated names.
function StudyYesNo({ result, question, t }) {
  const percent = (share) => Math.round(share * 100);
  const differs = result.answer_says && result.answer_says !== result.says;
  return (
    <div className={`mt-2 rounded-xl border p-2 text-[11px] space-y-0.5 ${differs ? 'bg-red-50 border-red-300 text-red-900' : 'bg-surface-container-low border-outline-variant/40'}`}>
      <p className="font-bold">
        {t.xchat_tuned} {question} {result.says === 'yes' ? t.xchat_yes : t.xchat_no}
      </p>
      {differs && <p className="font-semibold">{t.schat_tuned_differs}</p>}
      <details>
        <summary className="cursor-pointer">{t.schat_tuned_note.replace('{n}', result.n)}</summary>
        {t.xchat_tuned_measured
          .replace('{sensitivity}', percent(result.sensitivity))
          .replace('{specificity}', percent(result.specificity))}{' '}
        {t.xchat_tuned_score.replace('{p}', result.p_yes.toFixed(4)).replace('{cutoff}', result.cutoff.toFixed(4))}
      </details>
    </div>
  );
}

// The detector's own result beside the answer to the question it can check. Red when the two disagree.
function DetectorCheck({ result, onJump, t }) {
  const marks = result.slices;
  const differs = result.answer_says && (result.answer_says === 'yes') !== (marks.length > 0);
  return (
    <div className={`mt-2 rounded-xl border p-2 text-[11px] space-y-1 ${differs ? 'bg-red-50 border-red-300 text-red-900' : 'bg-surface-container-low border-outline-variant/40'}`}>
      {differs && <p className="font-bold">{t.schat_det_differs}</p>}
      <p className="font-semibold">{marks.length ? t.schat_det_marks : t.schat_det_none}</p>
      {marks.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {marks.map((i) => (
            <button key={i} type="button" onClick={() => onJump(i)} className="px-2 py-0.5 rounded-md text-[10px] font-bold border bg-amber-100 text-amber-950 border-amber-400 cursor-pointer">
              {t.vol_find_jump(i + 1)}
            </button>
          ))}
        </div>
      )}
      <p>{t.schat_det_limit}</p>
    </div>
  );
}

function Answer({ turn, question, nSlices, current, onJump, lang, t }) {
  const [original, setOriginal] = useState(false);
  const text = turn.translation && !original ? turn.translation : turn.answer;
  return (
    <div className="max-w-[92%] bg-white rounded-2xl rounded-tl-sm border border-outline-variant/30 shadow-sm p-3.5 text-xs leading-relaxed">
      {!text && turn.state === 'busy' && <p className="text-on-surface-variant animate-pulse">{t.schat_looking}</p>}
      {turn.untested && <p className="mb-1 font-semibold text-amber-800">{t.xchat_untested}</p>}
      <p className="whitespace-pre-wrap"><WithSliceLinks text={text} nSlices={nSlices} onJump={onJump} t={t} /></p>
      {turn.translation && (
        <button type="button" onClick={() => setOriginal(!original)} className="mt-1 text-[10px] text-primary underline cursor-pointer">
          {original ? t.xchat_show_translation : t.xchat_show_original}
        </button>
      )}
      {turn.repeats && <p className="mt-1 font-semibold text-amber-800">{t.xchat_repeats}</p>}
      {turn.state === 'stopped' && <p className="mt-1 font-semibold text-amber-800">{t.xchat_stopped}</p>}
      {turn.state === 'error' && <p className="mt-1 font-semibold text-red-700">{t.xchat_error} {turn.error}</p>}
      {turn.slices?.length > 0 && <SeenSlices indices={turn.slices} current={current} onJump={onJump} t={t} />}
      {turn.yesNo && <StudyYesNo result={turn.yesNo} question={question} t={t} />}
      {turn.detector && <DetectorCheck result={turn.detector} onJump={onJump} t={t} />}
      {turn.check?.flags
        ? <Check check={turn.check} lang={lang} t={t} />
        : turn.state !== 'busy' && !turn.detector && !turn.fixed && turn.answer && (
          <p className="mt-2 text-[11px] font-semibold text-amber-800 flex items-center gap-1">
            <span aria-hidden="true" className="material-symbols-outlined text-[14px]">info</span>
            {t.schat_no_check}
          </p>
        )}
    </div>
  );
}

export default function StudyChat({ study, status, onRefresh, onJump, onSlices, current, lang }) {
  const t = translations[lang] || translations.uz;
  const [turns, setTurns] = useState([]);
  const [input, setInput] = useState('');
  const [accepted, setAccepted] = useState(studyRemoteAccepted());
  const request = useRef(null);
  const thread = useRef(null);
  const busy = turns.at(-1)?.state === 'busy';

  useEffect(() => () => request.current?.abort(), []); // leaving the study stops the model
  // Scroll the conversation only, never the page away from the viewer
  useEffect(() => { if (thread.current) thread.current.scrollTop = thread.current.scrollHeight; }, [turns, status]);

  const questions = (status?.questions || []).filter((q) => !q.modality || sameModality(q.modality, study.modality));
  const shown = (turn) => {
    const ready = questions.find((q) => q.id === turn.questionId);
    return ready ? ready.text[lang] || ready.text.en : turn.question;
  };
  const last = turns.findLast((turn) => turn.state !== 'busy');
  const canFollowUp = last?.state === 'done' && !last.fixed;

  const ask = async (question, ready = null) => {
    if (!question.trim() || busy) return;
    const update = (change) => setTurns((all) => [...all.slice(0, -1), { ...all.at(-1), ...change(all.at(-1)) }]);
    // The model is shown its own complete English answers again; a stopped or failed one is left out.
    const history = turns.filter((turn) => turn.state === 'done').flatMap((turn) => [
      { role: 'user', text: turn.question, question_id: turn.questionId }, { role: 'assistant', text: turn.answer },
    ]);
    setTurns((all) => [...all, { question, questionId: ready?.id, answer: '', translation: '', slices: null, yesNo: null, detector: null, check: null, state: 'busy' }]);
    if (!ready) setInput('');
    const controller = new AbortController();
    request.current = controller;
    try {
      let finished = false;
      await apiStream('/api/study-chat', {
        patient_id: study.patient_id, study_id: study.study_id, lang, remote_ok: accepted,
        history: [...history, { role: 'user', text: question, question_id: ready?.id }],
      }, (event) => {
        if (event.type === 'text') update((turn) => ({ answer: turn.answer + event.text }));
        else if (event.type === 'translation') update((turn) => ({ translation: turn.translation + event.text }));
        else if (event.type === 'repeats') update(() => ({ repeats: true }));
        else if (event.type === 'fixed') update(() => ({ fixed: true })); // the app's own text, not the model's
        else if (event.type === 'untested_language') update(() => ({ untested: true }));
        else if (event.type === 'slices') {
          const indices = [...new Set(event.indices || [])].filter((i) => i >= 0 && i < study.n_slices).sort((a, b) => a - b);
          update(() => ({ slices: indices }));
          onSlices?.(indices);
        } else if (event.type === 'yes_no') update(() => ({ yesNo: event }));
        else if (event.type === 'detector') update(() => ({ detector: { ...event, slices: [...new Set(event.slices)] } }));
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
  const shownSlices = status.max_slices ? Math.min(status.max_slices, study.n_slices) : study.n_slices;
  const groups = (status.question_groups || []).filter((g) => (
    g.id === 'followup' ? canFollowUp : questions.some((q) => q.group === g.id)
  ));
  const readyQuestions = (
    <ReadyQuestions
      groups={groups}
      questions={questions}
      disabled={busy}
      canAsk={status.available}
      onPick={(q) => { thread.current?.focus(); ask(q.text[lang] || q.text.en, q); }}
      lang={lang}
      t={t}
    />
  );
  return (
    <>
      <div ref={thread} tabIndex={0} aria-label={t.vol_switch_volume} role="region" className="flex-1 min-h-0 p-4 overflow-y-auto space-y-4 bg-surface-container-low/30 scrollbar-thin">
        <p className="text-[11px] text-on-surface-variant">
          {t.schat_intro.replace('{k}', shownSlices).replace('{n}', study.n_slices)}
        </p>
        <p className="text-[11px] font-semibold text-amber-800">{t.schat_checked_only}</p>
        {status.available && !(status.languages || []).includes(lang) && (
          <p className="text-[11px] font-semibold text-amber-800">{t.schat_english_only}</p>
        )}
        {turns.map((turn, i) => (
          <div key={i} className="space-y-2">
            <p className="ml-auto w-fit max-w-[85%] bg-primary text-white rounded-2xl rounded-tr-sm p-3 text-xs whitespace-pre-wrap">{shown(turn)}</p>
            <Answer turn={turn} question={shown(turn)} nSlices={study.n_slices} current={current} onJump={onJump} lang={lang} t={t} />
          </div>
        ))}
      </div>

      <div className="p-3 bg-surface-container-low border-t border-outline-variant/30 flex flex-col gap-2">
        {!status.available ? (
          <>
            {readyQuestions}
            <ModelOff status={status} onRefresh={onRefresh} t={t} title={t.schat_off} />
          </>
        ) : status.remote && !accepted ? (
          <RemoteConsent
            lang={lang}
            title={t.schat_remote_title}
            text={t.schat_remote_text.replace('{k}', shownSlices)}
            accept={acceptStudyRemote}
            onAccept={() => setAccepted(true)}
          />
        ) : (
          <>
            {readyQuestions}
            <form onSubmit={(e) => { e.preventDefault(); ask(input); }} className="flex items-center gap-2">
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                maxLength={4000}
                aria-label={t.schat_placeholder}
                placeholder={t.schat_placeholder}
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
