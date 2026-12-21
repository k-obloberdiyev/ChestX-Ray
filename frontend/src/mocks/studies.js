// DEVELOPMENT ONLY: a stand-in for the CT/MRI endpoints of docs/VOLUME_DESIGN.md (Parts B and D) until the
// backend has them. main.jsx loads it only when `import.meta.env.DEV && VITE_MOCK_STUDIES === '1'`, so it is
// never part of a production build. Every slice is drawn here on a canvas from simple shapes: no real image,
// no patient data. Everything else (login, patients, X-rays) still goes to the real backend.

const realFetch = window.fetch.bind(window);
const RealXHR = window.XMLHttpRequest;
const SIZE = 512;
const MAX_SLICES = 24;
const NOTICE = 'Experimental - not validated. Research only, not for clinical use.';

const studies = []; // newest first
let seeded = false;
let counter = 0;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const json = (data, status = 200) => new Response(JSON.stringify(data), {
  status, headers: { 'Content-Type': 'application/json' },
});
const newId = () => `${Date.now().toString(16)}${(++counter).toString(16).padStart(4, '0')}mock`;

function makeStudy(patientId, modality, nSlices, description, daysAgo = 0) {
  const ct = modality === 'CT';
  return {
    study_id: newId(),
    patient_id: patientId,
    modality,
    body_part: ct ? 'CHEST' : 'HEAD',
    description,
    n_slices: nSlices,
    spacing: ct ? [2.5, 0.7, 0.7] : [3.0, 0.9, 0.9],
    presets: ct ? ['lung', 'mediastinum', 'bone'] : ['auto'],
    created_at: new Date(Date.now() - daysAgo * 86400000).toISOString(),
    notice: NOTICE,
  };
}

// The first patient whose studies are asked for gets two example studies, so lists and the viewer have
// something to show without an upload.
function seed(patientId) {
  if (seeded) return;
  seeded = true;
  studies.push(makeStudy(patientId, 'CT', 120, 'MOCK chest CT (synthetic)'));
  studies.push(makeStudy(patientId, 'MR', 60, 'MOCK brain MRI T1 (synthetic)', 1));
}

// ---- synthetic slices -------------------------------------------------------------------------------------

const inEllipse = (x, y, cx, cy, rx, ry) => ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;
const noise = (x, y, z) => {
  const n = Math.sin(x * 12.9898 + y * 78.233 + z * 37.719) * 43758.5453;
  return n - Math.floor(n);
};

// A chest "CT" in Hounsfield units: body, two lungs with vessels, heart, aorta, spine, ribs and one +50 HU
// nodule in the right lung around 45% of the way down.
function chestHU(x, y, f, z) {
  if (!inEllipse(x, y, 256, 270, 225, 165)) return -1000;
  const lung = 0.45 + 0.55 * Math.sin(Math.PI * Math.min(1, Math.max(0, f * 1.1)));
  let hu = inEllipse(x, y, 256, 270, 210, 150) ? 40 : -100; // muscle inside, fat at the edge
  if (inEllipse(x, y, 256, 392, 30, 28)) return inEllipse(x, y, 256, 392, 20, 18) ? 300 : 900; // vertebra
  for (let k = 0; k < 7; k += 1) { // ribs, shifting with the slice
    const a = Math.PI * (0.15 + k * 0.12) + f * 0.4;
    for (const side of [-1, 1]) {
      const rx = 256 + side * Math.cos(a) * 200;
      const ry = 270 - Math.sin(a) * 140;
      if (inEllipse(x, y, rx, ry, 9, 6)) return 800;
    }
  }
  const rightLung = inEllipse(x, y, 168, 255, 78 * lung, 112 * lung);
  const leftLung = inEllipse(x, y, 344, 255, 72 * lung, 108 * lung);
  if (rightLung || leftLung) {
    hu = -860 + noise(x, y, z) * 40;
    if (noise(Math.floor(x / 6), Math.floor(y / 6), z % 7) > 0.93) hu = -350; // vessels
    const dz = (f - 0.45) / 0.04;
    if (rightLung && Math.abs(dz) < 1) {
      const r = 14 * Math.sqrt(1 - dz * dz);
      if (inEllipse(x, y, 140, 215, r, r)) hu = 50;
    }
    return hu;
  }
  if (f > 0.35 && f < 0.9 && inEllipse(x, y, 290, 300, 72, 60)) return 45 + noise(x, y, z) * 10; // heart
  if (inEllipse(x, y, 232, 345, 17, 17)) return 50; // aorta
  return hu + (noise(x, y, z) - 0.5) * 20;
}

// A brain "MRI" (T1-like, 0..1): scalp, skull, CSF, grey and white matter, ventricles and one bright lesion.
function brainT1(x, y, f, z) {
  const s = Math.sqrt(Math.max(0, 1 - ((f - 0.5) / 0.56) ** 2));
  if (s <= 0.05) return 0;
  const [cx, cy] = [256, 256];
  if (!inEllipse(x, y, cx, cy, 185 * s, 215 * s)) return noise(x, y, z) * 0.03;
  if (!inEllipse(x, y, cx, cy, 175 * s, 205 * s)) return 0.75; // scalp fat
  if (!inEllipse(x, y, cx, cy, 165 * s, 195 * s)) return 0.08; // skull
  if (!inEllipse(x, y, cx, cy, 158 * s, 188 * s)) return 0.2; // CSF
  let v = inEllipse(x, y, cx, cy, 135 * s, 165 * s) ? 0.78 : 0.55;
  if (f > 0.35 && f < 0.7) {
    const vs = Math.sin(Math.PI * (f - 0.35) / 0.35);
    if (inEllipse(x, y, cx - 18, cy - 10, 12 * vs, 50 * vs) || inEllipse(x, y, cx + 18, cy - 10, 12 * vs, 50 * vs)) v = 0.15;
  }
  const dz = (f - 0.6) / 0.07;
  if (Math.abs(dz) < 1) {
    const r = 24 * Math.sqrt(1 - dz * dz);
    if (inEllipse(x, y, 330, 205, r, r)) v = 0.97;
    else if (inEllipse(x, y, 330, 205, r + 6, r + 6)) v = 0.35; // oedema rim
  }
  return v + (noise(x, y, z) - 0.5) * 0.04;
}

const WINDOWS = { lung: [-600, 1500], mediastinum: [40, 400], bone: [400, 1800], brain: [40, 80] };

async function renderSlice(study, i, preset) {
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(SIZE, SIZE);
  const f = study.n_slices > 1 ? i / (study.n_slices - 1) : 0.5;
  const [center, width] = WINDOWS[preset] || WINDOWS.mediastinum;
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const value = study.modality === 'CT'
        ? (chestHU(x, y, f, i) - (center - width / 2)) / width
        : brainT1(x, y, f, i);
      const g = Math.round(255 * Math.min(1, Math.max(0, value)));
      const o = (y * SIZE + x) * 4;
      image.data[o] = g;
      image.data[o + 1] = g;
      image.data[o + 2] = g;
      image.data[o + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  ctx.fillStyle = 'rgba(255, 196, 0, 0.85)';
  ctx.font = 'bold 13px sans-serif';
  ctx.fillText('SYNTHETIC MOCK - NOT A PATIENT', 10, SIZE - 12);
  await sleep(20 + Math.random() * 80); // a little network time, so loading states are seen
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}

// ---- chat -------------------------------------------------------------------------------------------------

const GROUPS = [
  { id: 'findings', name: { uz: 'Topilmalar', ru: 'Находки', en: 'Findings' } },
  { id: 'describe', name: { uz: 'Tavsif', ru: 'Описание', en: 'Describe' } },
];
const q = (id, modality, group, en, ru, uz) => ({ id, modality, group, text: { en, ru, uz } });
const QUESTIONS = [
  q('ct_nodule', 'CT', 'findings', 'Is there a lung nodule?', 'Есть ли узел в лёгком?', "O'pkada tugun bormi?"),
  q('ct_consolidation', 'CT', 'findings', 'Is there consolidation?', 'Есть ли консолидация?', 'Konsolidatsiya bormi?'),
  q('ct_effusion', 'CT', 'findings', 'Is there a pleural effusion?', 'Есть ли плевральный выпот?', 'Plevral suyuqlik bormi?'),
  q('ct_emphysema', 'CT', 'findings', 'Is there emphysema?', 'Есть ли эмфизема?', 'Emfizema bormi?'),
  q('ct_pneumothorax', 'CT', 'findings', 'Is there a pneumothorax?', 'Есть ли пневмоторакс?', 'Pnevmotoraks bormi?'),
  q('ct_nodes', 'CT', 'findings', 'Are there enlarged lymph nodes?', 'Есть ли увеличенные лимфоузлы?', 'Kattalashgan limfa tugunlari bormi?'),
  q('ct_describe', 'CT', 'describe', 'Describe this chest CT.', 'Опишите это КТ грудной клетки.', "Bu ko'krak KT sini tasvirlab bering."),
  q('mr_mass', 'MR', 'findings', 'Is there a mass?', 'Есть ли объёмное образование?', 'Hajmli hosila bormi?'),
  q('mr_bleeding', 'MR', 'findings', 'Is there bleeding?', 'Есть ли кровоизлияние?', 'Qon quyilish bormi?'),
  q('mr_midline', 'MR', 'findings', 'Is there a midline shift?', 'Есть ли смещение срединных структур?', "O'rta chiziq siljishi bormi?"),
  q('mr_ventricles', 'MR', 'findings', 'Are the ventricles enlarged?', 'Расширены ли желудочки?', 'Qorinchalar kengayganmi?'),
  q('mr_wm', 'MR', 'findings', 'Are there white-matter lesions?', 'Есть ли очаги в белом веществе?', "Oq moddada o'choqlar bormi?"),
  q('mr_describe', 'MR', 'describe', 'Describe this brain MRI.', 'Опишите это МРТ головного мозга.', 'Bu bosh miya MRT sini tasvirlab bering.'),
];

const pickSlices = (n, max) => (n <= max ? [...Array(n).keys()]
  : [...Array(max).keys()].map((k) => Math.round((k * (n - 1)) / (max - 1))));

function cannedAnswer(study, indices) {
  const near = (target) => indices.reduce((best, i) => (
    Math.abs(i / (study.n_slices - 1) - target) < Math.abs(best / (study.n_slices - 1) - target) ? i : best));
  const s = near(study.modality === 'CT' ? 0.45 : 0.6) + 1;
  if (study.modality === 'CT') {
    return {
      en: `MOCK ANSWER. On slice ${s} there is a small round soft-tissue density in the right lung, about 1 cm. `
        + `The other slices shown do not show consolidation or a pleural effusion. What lies between the ${indices.length} `
        + 'slices shown cannot be judged. A radiologist should review the full series.',
      ru: `ПРИМЕР ОТВЕТА. На срезе ${s} в правом лёгком видно небольшое округлое мягкотканное уплотнение, около 1 см. `
        + `На других показанных срезах консолидации и плеврального выпота нет. Что лежит между ${indices.length} `
        + 'показанными срезами, оценить нельзя. Всю серию должен посмотреть рентгенолог.',
    };
  }
  return {
    en: `MOCK ANSWER. On slice ${s} there is a bright round lesion in the right hemisphere with a dark rim, `
      + `about 2 cm. The ventricles look symmetric on the slices shown. What lies between the ${indices.length} slices `
      + 'shown cannot be judged. A radiologist should review the full series.',
    ru: `ПРИМЕР ОТВЕТА. На срезе ${s} в правом полушарии видно яркое округлое образование с тёмным ободком, `
      + `около 2 см. На показанных срезах желудочки симметричны. Что лежит между ${indices.length} показанными `
      + 'срезами, оценить нельзя. Всю серию должен посмотреть рентгенолог.',
  };
}

function chatStream(body, signal) {
  const study = studies.find((s) => s.study_id === body.study_id && s.patient_id === body.patient_id);
  if (!study) return json({ detail: 'Study not found' }, 404);
  if (!body.remote_ok) return json({ detail: 'Remote model: the doctor has not agreed to send images' }, 403);
  const indices = pickSlices(study.n_slices, MAX_SLICES);
  const answer = cannedAnswer(study, indices);
  const words = (text) => text.split(/(?<= )/);
  const events = [
    ...words(answer.en).map((text) => ({ type: 'text', text })),
    { type: 'slices', indices },
    ...(body.lang === 'ru' ? words(answer.ru).map((text) => ({ type: 'translation', text })) : []),
    { type: 'done' },
  ];
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    async start(controller) {
      await sleep(700); // the model "looks" first
      for (const event of events) {
        if (signal?.aborted) return;
        controller.enqueue(encoder.encode(`${JSON.stringify(event)}\n`));
        await sleep(event.type === 'slices' ? 300 : 35);
      }
      controller.close();
    },
  });
  return new Response(stream, { status: 200, headers: { 'Content-Type': 'application/x-ndjson' } });
}

// ---- routes -----------------------------------------------------------------------------------------------

async function route(url, options = {}) {
  const { pathname, searchParams } = new URL(url, window.location.origin);
  const method = (options.method || 'GET').toUpperCase();
  let m;
  if (method === 'GET' && pathname === '/api/studies/status') {
    return json({ enabled: true, notice: NOTICE, max_upload_mb: 1024, accepted: ['.dcm', '.zip', '.nii', '.nii.gz'] });
  }
  if (method === 'GET' && pathname === '/api/study-chat/status') {
    return json({
      available: true, reason: '', remote: true, notice: NOTICE, languages: ['en', 'ru'],
      question_groups: GROUPS, questions: QUESTIONS, max_slices: MAX_SLICES,
    });
  }
  if (method === 'POST' && pathname === '/api/study-chat') {
    return chatStream(JSON.parse(options.body || '{}'), options.signal);
  }
  if (method === 'GET' && (m = pathname.match(/^\/api\/patients\/([^/]+)\/studies$/))) {
    const pid = decodeURIComponent(m[1]);
    seed(pid);
    return json(studies.filter((s) => s.patient_id === pid));
  }
  if ((m = pathname.match(/^\/api\/studies\/([^/]+)\/slices\/(\d+)$/)) && method === 'GET') {
    const study = studies.find((s) => s.study_id === m[1]);
    const i = Number(m[2]);
    if (!study || i >= study.n_slices) return json({ detail: 'Slice not found' }, 404);
    const preset = searchParams.get('preset') || study.presets[0];
    if (!study.presets.includes(preset)) return json({ detail: 'Unknown preset' }, 400);
    const blob = await renderSlice(study, i, preset);
    return new Response(blob, { status: 200, headers: { 'Content-Type': 'image/png', 'Cache-Control': 'private, max-age=3600' } });
  }
  if ((m = pathname.match(/^\/api\/studies\/([^/]+)$/)) && m[1] !== 'status') {
    const index = studies.findIndex((s) => s.study_id === m[1]);
    if (index < 0) return json({ detail: 'Study not found' }, 404);
    if (method === 'DELETE') {
      studies.splice(index, 1);
      return json({ ok: true });
    }
    if (method === 'GET') return json(studies[index]);
  }
  return null; // not a study endpoint: the real backend answers
}

window.fetch = async (input, options = {}) => {
  const url = typeof input === 'string' ? input : input.url;
  const mocked = await route(url, options);
  return mocked || realFetch(input, options);
};

// POST /api/studies goes through apiUpload (XMLHttpRequest, for progress): answer it here.
async function createStudy(form, token) {
  const files = form.getAll('files');
  let patientId = form.get('existing_patient_id');
  if (!patientId) {
    // Make a real patient, so the new study has someone to belong to in the patient list
    const res = await realFetch('/api/patients', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: token } : {}) },
      body: JSON.stringify({
        name: `${form.get('last_name') || ''} ${form.get('first_name') || ''}`.trim() || 'Mock Patient',
        age: Number(form.get('age')) || 0, gender: form.get('gender') || 'Erkak', phone: '', medical_status: 'Nazoratda',
      }),
    }).catch(() => null);
    patientId = res?.ok ? (await res.json()).id : 'MOCK-1';
  }
  const names = files.map((f) => f.name.toLowerCase()).join(' ');
  const modality = form.get('modality') || (/brain|head|mri|\bmr\b|t1|t2|flair/.test(names) ? 'MR' : 'CT');
  const volumeFile = files.length === 1 && /\.(zip|nii|nii\.gz)$/.test(names);
  const nSlices = volumeFile ? 96 : Math.min(200, Math.max(40, files.length));
  const study = makeStudy(patientId, modality, nSlices, modality === 'CT' ? 'MOCK chest CT (synthetic)' : 'MOCK brain MRI (synthetic)');
  seeded = true;
  studies.unshift(study);
  return study;
}

class MockXHR extends RealXHR {
  open(method, url, ...rest) {
    this.mock = method.toUpperCase() === 'POST' && new URL(url, window.location.origin).pathname === '/api/studies';
    this.headers = {};
    if (!this.mock) super.open(method, url, ...rest);
  }

  setRequestHeader(name, value) {
    if (this.mock) this.headers[name] = value;
    else super.setRequestHeader(name, value);
  }

  abort() {
    if (!this.mock) return super.abort();
    this.aborted = true;
    this.onabort?.();
    return undefined;
  }

  async send(body) {
    if (!this.mock) return super.send(body);
    const total = body.getAll('files').reduce((sum, f) => sum + f.size, 0) || 1;
    for (let step = 1; step <= 10; step += 1) {
      await sleep(120);
      if (this.aborted) return undefined;
      this.upload.onprogress?.({ lengthComputable: true, loaded: (total * step) / 10, total });
    }
    await sleep(1200); // the server reads the slices
    if (this.aborted) return undefined;
    const study = await createStudy(body, this.headers.Authorization);
    Object.defineProperty(this, 'status', { value: 200 });
    Object.defineProperty(this, 'responseText', { value: JSON.stringify(study) });
    this.getResponseHeader = () => 'application/json';
    this.onload?.();
    return undefined;
  }
}
window.XMLHttpRequest = MockXHR;

console.info('[mock] CT/MRI endpoints are mocked with synthetic slices (VITE_MOCK_STUDIES=1)');
