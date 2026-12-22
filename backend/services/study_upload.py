"""Receiving a CT/MRI upload: a multipart body with many files, streamed straight to a temp folder.

FastAPI's own `File(...)` parameters read the whole body before the endpoint runs, so a 5 GB upload or
50 000 files would be received in full before any limit is checked. Here the body is parsed as it arrives
and refused as soon as it passes the file-count or size cap. Only small form fields are kept in memory.

Files are saved under made-up names (00001, 00002.nii.gz, ...): the uploaded name is never used as a path (no
traversal, no odd characters) and never stored, since it often carries the patient's name. Only the extension
survives, and only for .zip/.nii/.nii.gz; DICOM is recognised by its content, whatever it is called (IM0001,
1.2.840.113619..., 00012_IM0001.dcm), and a zip is recognised by its first bytes too.
"""
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from fastapi.concurrency import run_in_threadpool

try:
    from python_multipart.multipart import MultipartParser, parse_options_header
except ModuleNotFoundError:  # python-multipart before 0.0.13
    from multipart.multipart import MultipartParser, parse_options_header

FILE_FIELD = "files"
# Multipart framing around each file (boundary, part headers) and the small form fields, on top of the file
# bytes themselves. A body bigger than the file cap plus this is refused from its Content-Length alone.
PART_OVERHEAD_BYTES = 1024
FORM_OVERHEAD_BYTES = 64 * 1024
ZIP_MAGIC = b"PK\x03\x04"


class UploadRefused(Exception):
    """An upload that breaks a limit or is not a multipart form. The message is shown to the user."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ReceivedUpload:
    files: list[Path] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)
    file_bytes: int = 0


def _suffix(filename: str, keep: tuple[str, ...]) -> str:
    """The extension the loader needs (.zip, .nii, .nii.gz, .dcm), or "" for anything else."""
    name = filename.lower()
    return next((ext for ext in sorted(keep, key=len, reverse=True) if name.endswith(ext)), "")  # .nii.gz first


class _Receiver:
    """python-multipart callbacks: file parts go to disk, form fields to a dict, limits checked on every chunk."""

    def __init__(self, dest: Path, *, max_files: int, max_bytes: int, max_fields: int, max_field_bytes: int,
                 suffixes: tuple[str, ...]):
        self.dest, self.suffixes = dest, suffixes
        self.max_files, self.max_bytes = max_files, max_bytes
        self.max_fields, self.max_field_bytes = max_fields, max_field_bytes
        self.result = ReceivedUpload()
        self.complete = False  # set when the closing boundary arrives: a cut-off body never gets here
        self.n_fields = 0
        # (file, bytes) to write, or (file, None) to close it: done in a worker thread after each network chunk
        self.pending: list[tuple[BinaryIO, bytes | None]] = []
        self._open: list[BinaryIO] = []
        self._header_name, self._header_value, self._disposition = b"", b"", b""
        self._file: BinaryIO | None = None
        self._field_name: str | None = None
        self._field_data = bytearray()

    # --- python-multipart callbacks --------------------------------------------------------------------------------

    def on_part_begin(self) -> None:
        self._disposition, self._file, self._field_name = b"", None, None
        self._field_data = bytearray()

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_name += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += data[start:end]

    def on_header_end(self) -> None:
        if self._header_name.lower() == b"content-disposition":
            self._disposition = self._header_value
        self._header_name, self._header_value = b"", b""

    def on_headers_finished(self) -> None:
        _, options = parse_options_header(self._disposition)
        name = options.get(b"name", b"").decode("utf-8", "replace")
        if b"filename" in options:
            if name != FILE_FIELD:
                raise UploadRefused(f"Fayllar '{FILE_FIELD}' maydonida yuborilishi kerak.")
            if len(self.result.files) >= self.max_files:
                raise UploadRefused(f"Fayllar soni juda ko'p: bitta tekshiruvda eng ko'pi {self.max_files} ta.")
            filename = options[b"filename"].decode("utf-8", "replace")
            path = self.dest / f"{len(self.result.files) + 1:05d}{_suffix(filename, self.suffixes)}"
            self._file = open(path, "wb")  # noqa: SIM115 -- closed by flush() or close()
            self._open.append(self._file)
            self.result.files.append(path)
        else:
            self.n_fields += 1
            if self.n_fields > self.max_fields:
                raise UploadRefused("Formada maydonlar juda ko'p.")
            self._field_name = name

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        chunk = data[start:end]
        if self._file is not None:
            self.result.file_bytes += len(chunk)
            if self.result.file_bytes > self.max_bytes:
                raise UploadRefused(f"Fayl hajmi juda katta: bitta tekshiruv eng ko'pi {self.max_bytes // 2**20} MB.",
                                    status_code=413)
            self.pending.append((self._file, chunk))
        else:
            self._field_data += chunk
            if len(self._field_data) > self.max_field_bytes:
                raise UploadRefused("Forma maydoni juda uzun.")

    def on_part_end(self) -> None:
        if self._file is not None:
            self.pending.append((self._file, None))
            self._file = None
        elif self._field_name:
            self.result.fields[self._field_name] = self._field_data.decode("utf-8", "replace")

    def on_end(self) -> None:
        self.complete = True

    # --- helpers ---------------------------------------------------------------------------------------------------

    def callbacks(self) -> dict:
        return {name: getattr(self, name) for name in (
            "on_part_begin", "on_header_field", "on_header_value", "on_header_end", "on_headers_finished",
            "on_part_data", "on_part_end", "on_end")}

    def flush(self) -> None:
        for f, chunk in self.pending:
            if chunk is None:
                f.close()
            else:
                f.write(chunk)
        self.pending.clear()

    def close(self) -> None:
        """Close every file, also after an error halfway through a part."""
        for f in self._open:
            f.close()


def _feed(step, *args) -> None:
    try:
        step(*args)
    except UploadRefused:
        raise
    except Exception:  # noqa: BLE001 -- python-multipart raises its own types for a broken body
        raise UploadRefused("Yuklangan forma buzilgan.") from None


async def receive_upload(headers, stream: AsyncIterator[bytes], dest: Path, *, max_files: int, max_bytes: int,
                         max_fields: int, max_field_bytes: int, suffixes: tuple[str, ...]) -> ReceivedUpload:
    """Parse a multipart/form-data body into `dest` (an empty folder the caller deletes afterwards)."""
    kind, params = parse_options_header(headers.get("content-type", ""))
    if kind != b"multipart/form-data" or not params.get(b"boundary"):
        raise UploadRefused("So'rov multipart/form-data shaklida bo'lishi kerak.")

    max_body = max_bytes + max_files * PART_OVERHEAD_BYTES + FORM_OVERHEAD_BYTES
    declared = headers.get("content-length", "")
    if declared.isdigit() and int(declared) > max_body:  # refused before a single byte is read
        raise UploadRefused(f"Fayl hajmi juda katta: bitta tekshiruv eng ko'pi {max_bytes // 2**20} MB.",
                            status_code=413)

    receiver = _Receiver(dest, max_files=max_files, max_bytes=max_bytes, max_fields=max_fields,
                         max_field_bytes=max_field_bytes, suffixes=suffixes)
    parser = MultipartParser(params[b"boundary"], receiver.callbacks())
    received = 0
    try:
        async for chunk in stream:
            received += len(chunk)
            if received > max_body:  # no Content-Length (chunked), or one that lied
                raise UploadRefused(f"Fayl hajmi juda katta: bitta tekshiruv eng ko'pi {max_bytes // 2**20} MB.",
                                    status_code=413)
            _feed(parser.write, chunk)
            if receiver.pending:
                # Disk writes run in a worker thread so the event loop keeps serving other requests
                await run_in_threadpool(receiver.flush)
        _feed(parser.finalize)
        receiver.flush()
    finally:
        receiver.close()
    if not receiver.complete:  # the stream ended early: never load (and save) half a study
        raise UploadRefused("Yuklash to'liq emas: fayllar oxirigacha kelmadi.")
    await run_in_threadpool(_name_zips_by_content, receiver.result.files)
    return receiver.result


def _name_zips_by_content(files: list[Path]) -> None:
    """A zip saved without its .zip name would be skipped as "not DICOM": give it the name the loader needs."""
    for k, path in enumerate(files):
        if path.suffix == "":
            with open(path, "rb") as f:
                if f.read(4) == ZIP_MAGIC:
                    files[k] = path.rename(path.with_suffix(".zip"))
