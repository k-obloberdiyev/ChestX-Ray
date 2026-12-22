import { apiFetch } from './api';

// CT and MRI studies (experimental): helpers shared by the upload, the viewer and the study lists.

// The server answers 404 when CT/MRI is switched off (configs/volume.yaml), and then the app shows no trace
// of it. Asked once per page load; a failed request is not remembered, so the next page asks again.
let statusRequest = null;
export function getStudiesStatus() {
  if (!statusRequest) {
    statusRequest = apiFetch('/api/studies/status')
      .then((res) => (res.ok ? res.json() : { enabled: false }))
      .catch(() => {
        statusRequest = null;
        return { enabled: false };
      });
  }
  return statusRequest;
}

export const DEFAULT_ACCEPTED = ['.dcm', '.zip', '.nii', '.nii.gz'];

// Files a study folder often holds besides the images. DICOM files frequently have no extension at all, or a
// numeric one ("1.2.840.113619.2.55.3.1"), so anything that is not clearly something else is sent along.
const NOT_IMAGES = ['.txt', '.xml', '.json', '.htm', '.html', '.pdf', '.jpg', '.jpeg', '.png', '.bmp', '.gif',
  '.ini', '.inf', '.exe', '.dll', '.bat', '.sh', '.md', '.csv', '.log', '.db', '.lnk', '.url', '.plist'];

const extensionOf = (name) => {
  const lower = name.toLowerCase();
  if (lower.endsWith('.nii.gz')) return '.nii.gz';
  const dot = lower.lastIndexOf('.');
  return dot <= 0 ? '' : lower.slice(dot);
};

export const isNifti = (file) => ['.nii', '.nii.gz'].includes(extensionOf(file.name));

// Split picked or dropped files into the ones to upload and the ones left out (hidden files, DICOMDIR index,
// documents, pictures). `accepted` comes from /api/studies/status.
export function sortStudyFiles(files, accepted = DEFAULT_ACCEPTED) {
  const keep = [];
  const skipped = [];
  for (const file of files) {
    const name = file.name;
    const ext = extensionOf(name);
    const looksLikeDicom = ext === '' || /^\.\d+$/.test(ext);
    const ok = file.size > 0 && !name.startsWith('.') && name.toUpperCase() !== 'DICOMDIR'
      && (accepted.includes(ext) || (looksLikeDicom && !NOT_IMAGES.includes(ext)));
    (ok ? keep : skipped).push(file);
  }
  return { keep, skipped };
}

// A dropped folder arrives as directory entries: walk them (readEntries returns at most ~100 entries a call).
export async function filesFromDrop(dataTransfer) {
  const entries = [...(dataTransfer.items || [])]
    .map((item) => (item.kind === 'file' && item.webkitGetAsEntry ? item.webkitGetAsEntry() : null));
  if (!entries.some((entry) => entry?.isDirectory)) return [...dataTransfer.files];
  const files = [];
  const walk = async (entry) => {
    if (!entry) return;
    if (entry.isFile) {
      files.push(await new Promise((resolve, reject) => entry.file(resolve, reject)));
      return;
    }
    const reader = entry.createReader();
    for (;;) {
      const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
      if (!batch.length) break;
      for (const child of batch) await walk(child);
    }
  };
  for (const entry of entries) await walk(entry);
  return files;
}

export const formatBytes = (bytes) => (
  bytes >= 1024 * 1024 * 1024 ? `${(bytes / 1024 ** 3).toFixed(1)} GB`
    : bytes >= 1024 * 1024 ? `${(bytes / 1024 ** 2).toFixed(1)} MB`
      : `${Math.max(1, Math.round(bytes / 1024))} KB`
);

// "CT" / "MR" as the doctor reads it, in the interface language
export const modalityName = (modality, t) => t.vol_modality?.[modality] || modality;
export const presetName = (preset, t) => t.vol_presets?.[preset] || preset;

// The server sends ISO timestamps; the rest of the app shows "YYYY-MM-DD HH:MM"
export const studyDate = (iso) => {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const pad = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
};

// Jump targets in an answer: "slice 12", "slices 12", "SLICE 12 of 80", and the Uzbek and Russian words.
// (\b only knows Latin letters, so the start of the word is found with a look-behind.)
export const SLICE_MENTION = /(?<![\p{L}\p{N}])(slices?|kesim|kesma|срез\p{L}*)\s+(\d{1,4})/giu;
