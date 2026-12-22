"""The Series a CT or MRI study is loaded into, and the volume config.

A Series holds the voxels and a few descriptive fields, nothing else: no patient name, ID, birth date,
study date, institution or private tag survives loading. Its uid is a fresh random id, never the DICOM
SeriesInstanceUID (which can be linked back to the hospital's records).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "volume.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


class VolumeError(ValueError):
    """A study that cannot be loaded or shown. The message is safe to show to the user."""


@dataclass
class Series:
    uid: str                  # a new random id, never the DICOM SeriesInstanceUID
    modality: str             # "CT" | "MR"
    description: str          # SeriesDescription, cut to 64 chars ("" if missing)
    body_part: str            # BodyPartExamined upper-case, "" if missing
    pixels: np.ndarray        # (z, y, x) float32; CT in Hounsfield units, MR raw intensities
    spacing: tuple[float, float, float]  # (z, y, x) mm
    source: str               # "dicom" | "nifti"
    orientation: str = "axial"  # "axial" | "coronal" | "sagittal" | "oblique" | "" (unknown); NIfTI is made axial

    @property
    def n_slices(self) -> int:
        return int(self.pixels.shape[0])
