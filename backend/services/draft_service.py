"""Draft report for the web app: MedGemma draft (+ LoRA adapter), classifier scores, consistency flags.

Models load once at startup (`DRAFTER.load()`). Anything missing (the [vlm] extra, Hugging Face
access, CheXbert) is logged and reported in `status()`; the endpoint then still returns the
classifier scores, so the page degrades instead of failing.
"""
import ipaddress
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from fastapi import HTTPException

from backend.config import PROJECT_ROOT
from backend.core.ml.model_manager import get_model
from backend.utils import check_plausible_xray, validate_and_load_image
from cxr.classifier import predict, to_gray_uint8
from cxr.hybrid import check, classifier_hint, load_thresholds, map_scores
from cxr.hybrid import load_config as load_hybrid_config
from cxr.vlm.chat import stop_repeats
from cxr.vlm.infer import build_messages, load_template, load_vlm, parse_output
from cxr.vlm.serving import LocalVLM, RemoteVLM, VLMUnavailable

logger = logging.getLogger("chest_xray_backend")
ROOT = Path(PROJECT_ROOT)


def read_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def is_private_link(url: str) -> bool:
    """True if X-rays sent to this address cannot be read on the way: https, or this machine (SSH tunnel)."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return True
    try:
        local = parts.hostname == "localhost" or ipaddress.ip_address(parts.hostname or "").is_loopback
    except ValueError:  # a host name other than localhost
        local = False
    return parts.scheme == "http" and local


class ReportDrafter:
    def __init__(self) -> None:
        app_cfg = read_yaml("app.yaml")
        self.cfg, self.server_cfg = app_cfg["draft"], app_cfg["vlm_server"]
        self.vlm_cfg = read_yaml("vlm.yaml")
        self.thinking = read_yaml("chat.yaml")["thinking_markers"]
        self.prompt_dir = ROOT / self.vlm_cfg["prompt_dir"]
        hybrid = load_hybrid_config()
        self.label_map = hybrid["label_map"]
        self.thresholds = load_thresholds(ROOT / hybrid["thresholds_path"], list(self.label_map.values()),
                                          hybrid["default_threshold"])
        self.vlm: LocalVLM | RemoteVLM | None = None
        self.remote = False  # True: X-rays leave this machine, so the UI must ask first
        self.template = load_template(self.cfg["prompt"], self.prompt_dir)
        self.box_template = load_template("boxes", self.prompt_dir) if self.cfg["box_pass"] else None
        self.labeler: Callable | None = None
        self.vlm_reason: str | None = "disabled in configs/app.yaml (start with AVICENNA_VLM=1 to enable)"
        self.flags_reason: str | None = "needs the draft report model"

    def enabled(self) -> bool:
        env = os.environ.get("AVICENNA_VLM")
        return env == "1" if env is not None else bool(self.cfg["vlm_enabled"])

    def load(self) -> None:
        """Load the VLM (or connect to its server) and CheXbert. Never raises: failures become status reasons."""
        url = os.environ.get("AVICENNA_VLM_URL") or self.server_cfg["url"]
        if url:
            if not is_private_link(url):
                self.vlm_reason = "refused: the model server must use https, or http on localhost (SSH tunnel)"
                logger.warning("Model server %s", self.vlm_reason)
                return
            self.vlm = RemoteVLM(url, self.server_cfg["connect_timeout"], self.server_cfg["read_timeout"])
            self.remote, self.vlm_reason = True, None
        elif not self.enabled() or not self._load_local():
            return
        self._load_labeler()

    def _load_local(self) -> bool:
        try:
            model_id = os.environ.get("AVICENNA_VLM_MODEL") or self.vlm_cfg["model_id"]
            model, processor = load_vlm(model_id, self.vlm_cfg["dtype"], self.vlm_cfg["load_in_4bit"],
                                        half_math=self.vlm_cfg["half_math"],
                                        remembered_images=self.vlm_cfg["remembered_images"])
            adapter = None
            if (ROOT / self.cfg["adapter"]).exists():
                from peft import PeftModel

                adapter = self.cfg["adapter"]
                model = PeftModel.from_pretrained(model, str(ROOT / adapter)).eval()
            self.vlm, self.vlm_reason = LocalVLM(model, processor, model_id, adapter), None
            logger.info("Draft VLM loaded: %s (adapter: %s)", model_id, adapter or "none")
            return True
        except Exception as e:  # noqa: BLE001 -- any failure means "run without the VLM"
            logger.warning("Draft VLM unavailable: %s", e)
            self.vlm_reason = f"could not load the model ({type(e).__name__}: {e})"
            return False

    def _load_labeler(self) -> None:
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
        info, reason = None, self.vlm_reason
        if self.vlm is not None:
            try:
                info = self.vlm.info()  # asks a remote server each time: it can go away or come back
            except VLMUnavailable as e:
                reason = str(e)
        return {
            "notice": self.cfg["notice"],
            "vlm_available": info is not None,
            "vlm_reason": reason,
            "remote": self.remote,
            "adapter": info["adapter"] if info else None,
            "flags_available": self.labeler is not None,
            "flags_reason": self.flags_reason,
        }

    def _generate(self, record: dict, template: str, image_root: str, base_model: bool = False) -> dict:
        # The boxes pass runs the base model: the adapter was never trained to draw boxes.
        messages = build_messages(record, template, image_root, self.vlm_cfg["system_prompt"])
        pieces = self.vlm.stream(messages, self.vlm_cfg["max_new_tokens"], self.thinking, use_adapter=not base_model)
        return parse_output("".join(stop_repeats(pieces)))

    def draft(self, current: bytes, prior: bytes | None = None, indication: str | None = None,
              prior_report: str | None = None) -> dict:
        cur_np, cur_pil = validate_and_load_image(current)
        check_plausible_xray(cur_np)
        # Checked before anything else, so a CT or MRI prior is refused even when the model is off and would not use it
        prior_pil = None
        if prior:
            prior_np, prior_pil = validate_and_load_image(prior)
            check_plausible_xray(prior_np)
        raw = predict(to_gray_uint8(cur_np), model=get_model())
        scores = map_scores(raw, self.label_map)
        result = {**self.status(), "report": None, "flags": None,
                  "classifier": {"raw": raw, "scores": scores, "thresholds": self.thresholds}}
        if not result["vlm_available"]:
            return result

        try:
            pred, boxes = self._report(cur_pil, prior_pil, indication, prior_report, scores)
        except VLMUnavailable as e:  # the server went away: the classifier result is still worth showing
            return {**result, "vlm_available": False, "vlm_reason": str(e)}

        result["report"] = {"findings": pred["findings"], "impression": pred["impression"], "boxes": boxes}
        if self.labeler is not None:
            from cxr.eval import report_text

            result["flags"] = check(scores, self.labeler([report_text(pred, "both")])[0], self.thresholds)
        return result

    def _report(self, cur_pil, prior_pil, indication, prior_report, scores) -> tuple[dict, list[dict]]:
        with tempfile.TemporaryDirectory() as tmp:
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
        return pred, boxes


DRAFTER = ReportDrafter()


def require_remote_consent(remote_ok: bool, images: str = "X-rays") -> None:
    """With a model server, no image leaves this machine until the doctor has agreed."""
    if DRAFTER.remote and not remote_ok:
        raise HTTPException(status_code=403, detail=f"{images} go to a remote GPU: accept this first")
