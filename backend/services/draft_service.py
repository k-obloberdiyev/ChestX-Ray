"""Draft report for the web app: MedGemma draft (+ LoRA adapter), classifier scores, consistency flags.

Models load once at startup (`DRAFTER.load()`). Anything missing (the [vlm] extra, Hugging Face
access, CheXbert) is logged and reported in `status()`; the endpoint then still returns the
classifier scores, so the page degrades instead of failing.
"""
import contextlib
import logging
import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from backend.config import PROJECT_ROOT
from backend.core.ml.model_manager import get_model
from backend.utils import check_plausible_xray, validate_and_load_image
from cxr.classifier import predict, to_gray_uint8
from cxr.hybrid import check, classifier_hint, load_thresholds, map_scores
from cxr.hybrid import load_config as load_hybrid_config

logger = logging.getLogger("chest_xray_backend")
ROOT = Path(PROJECT_ROOT)


def _yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text())


class ReportDrafter:
    def __init__(self) -> None:
        self.cfg = _yaml("app.yaml")["draft"]
        self.vlm_cfg = _yaml("vlm.yaml")
        hybrid = load_hybrid_config()
        self.label_map = hybrid["label_map"]
        self.thresholds = load_thresholds(ROOT / hybrid["thresholds_path"], list(self.label_map.values()),
                                          hybrid["default_threshold"])
        self.model: Any = None
        self.processor: Any = None
        self.template = ""  # set together with the model
        self.box_template: str | None = None
        self.labeler: Callable | None = None
        self.adapter: str | None = None
        self.vlm_reason: str | None = "disabled in configs/app.yaml (start with AVICENNA_VLM=1 to enable)"
        self.flags_reason: str | None = "needs the draft report model"
        self._lock = threading.Lock()  # one generation at a time: there is one model in memory

    def enabled(self) -> bool:
        env = os.environ.get("AVICENNA_VLM")
        return env == "1" if env is not None else bool(self.cfg["vlm_enabled"])

    def load(self) -> None:
        """Load the VLM (+ adapter) and CheXbert. Never raises: failures become status reasons."""
        if not self.enabled():
            return
        try:
            from cxr.vlm.infer import load_template, load_vlm

            model_id = os.environ.get("AVICENNA_VLM_MODEL") or self.vlm_cfg["model_id"]
            model, processor = load_vlm(model_id, self.vlm_cfg["dtype"], self.vlm_cfg["load_in_4bit"])
            adapter = ROOT / self.cfg["adapter"]
            if adapter.exists():
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(adapter)).eval()
                self.adapter = self.cfg["adapter"]
            prompt_dir = ROOT / self.vlm_cfg["prompt_dir"]
            self.template = load_template(self.cfg["prompt"], prompt_dir)
            self.box_template = load_template("boxes", prompt_dir) if self.cfg["box_pass"] else None
            self.model, self.processor, self.vlm_reason = model, processor, None
            logger.info("Draft VLM loaded: %s (adapter: %s)", model_id, self.adapter or "none")
        except Exception as e:  # noqa: BLE001 -- any failure means "run without the VLM"
            logger.warning("Draft VLM unavailable: %s", e)
            self.vlm_reason = f"could not load the model ({type(e).__name__}: {e})"
            return
        if not self.cfg["flags_enabled"]:
            self.flags_reason = "disabled in configs/app.yaml"
            return
        try:
            from cxr.eval import CheXbertLabeler

            self.labeler, self.flags_reason = CheXbertLabeler(), None
        except Exception as e:  # noqa: BLE001 -- flags are optional
            logger.warning("Consistency flags unavailable: %s", e)
            self.flags_reason = f"could not load CheXbert ({type(e).__name__}: {e})"

    def status(self) -> dict:
        return {
            "notice": self.cfg["notice"],
            "vlm_available": self.model is not None,
            "vlm_reason": self.vlm_reason,
            "adapter": self.adapter,
            "flags_available": self.labeler is not None,
            "flags_reason": self.flags_reason,
        }

    def _generate(self, record: dict, template: str, image_root: str, base_model: bool = False) -> dict:
        from cxr.vlm.infer import predict_records

        # The boxes pass runs the base model: the adapter was never trained to draw boxes.
        off = self.model.disable_adapter() if base_model and self.adapter else contextlib.nullcontext()
        with off:
            return next(iter(predict_records([record], self.model, self.processor, template, image_root,
                                             self.vlm_cfg["system_prompt"], 1, self.vlm_cfg["max_new_tokens"])))

    def draft(self, current: bytes, prior: bytes | None = None, indication: str | None = None,
              prior_report: str | None = None) -> dict:
        cur_np, cur_pil = validate_and_load_image(current)
        check_plausible_xray(cur_np)
        raw = predict(to_gray_uint8(cur_np), model=get_model())
        scores = map_scores(raw, self.label_map)
        result = {**self.status(), "report": None, "flags": None,
                  "classifier": {"raw": raw, "scores": scores, "thresholds": self.thresholds}}
        if self.model is None:
            return result
        prior_pil = None
        if prior:
            prior_np, prior_pil = validate_and_load_image(prior)
            check_plausible_xray(prior_np)

        with tempfile.TemporaryDirectory() as tmp, self._lock:
            cur_pil.convert("RGB").save(Path(tmp) / "current.png")
            record = {"study_id": "upload", "image": "current.png", "indication": (indication or "").strip() or None,
                      "classifier_hint": classifier_hint(scores, self.thresholds)}
            if prior_pil is not None:
                prior_pil.convert("RGB").save(Path(tmp) / "prior.png")
                record.update(prior_image="prior.png", prior_report=(prior_report or "").strip() or None)
            pred = self._generate(record, self.template, tmp)
            boxes = pred["boxes"] or []  # None = the output had no BOXES section
            if self.box_template is not None and not boxes:
                boxes = self._generate(record, self.box_template, tmp, base_model=True)["boxes"] or []

        result["report"] = {"findings": pred["findings"], "impression": pred["impression"], "boxes": boxes}
        if self.labeler is not None:
            from cxr.eval import report_text

            result["flags"] = check(scores, self.labeler([report_text(pred, "both")])[0], self.thresholds)
        return result


DRAFTER = ReportDrafter()
