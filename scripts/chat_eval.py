"""Is zero-shot MedGemma chat good enough to build on? Public IU X-ray only.

    python scripts/chat_eval.py --data-root <folder with indiana_reports.csv> --out <dir>
    python scripts/chat_eval.py --data-root <dir> --out <dir> --n-per-class 1      # quick check that it runs
    python scripts/chat_eval.py --debug --data-root <dir> --out <dir> --model trl-internal-testing/tiny-Gemma3ForConditionalGeneration

1. Yes/no questions ("Is there a pleural effusion?") on equal numbers of X-rays with and without
   each finding, scored against the dataset's own labels, two ways:
   - forced choice: is "yes" or "no" more likely as the first word of the answer? Fair to models that
     open with a preamble. Also gives AUC, which needs no yes/no cut-off.
   - free text: the first yes/no in a short answer, as a reader would see it.
   The question is identical for every image and answers are deterministic, so a model that ignores
   the picture scores exactly 0.50.
2. The same questions about a blank image: what does it say when there is nothing to see?
3. Open questions in English, Uzbek and Russian, saved for a person to read.

Writes results.json, yes_no.csv and open_answers.md. --debug: 1 X-ray per class, short answers, CPU.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import pandas as pd
from PIL import Image

from cxr.classifier import predict
from cxr.data.build import iu_xray_studies, pick_frontal
from cxr.vlm.chat import answer, build_chat_messages, translation_messages, yes_probability
from cxr.vlm.infer import generate, load_config, load_template, load_vlm

ROOT = Path(__file__).resolve().parent.parent
YES_NO = "Answer with one word: yes or no."
CAPTION = "Chest X-ray (frontal view):"


def headings(mesh: str) -> set[str]:
    """'Cardiomegaly/mild;Pleural Effusion/left' -> {'cardiomegaly', 'pleural effusion'}."""
    return {part.split("/")[0].strip().lower() for part in str(mesh).split(";") if part.strip()}


def load_studies(root: Path, data_cfg: dict, split: str) -> pd.DataFrame:
    """One frontal image per study in `split`, with its set of label headings."""
    cols = {k: data_cfg[k] for k in ("reports_csv", "projections_csv", "images_dir")}
    df = pick_frontal(iu_xray_studies(root, **cols, split_fractions=data_cfg["split"], seed=data_cfg["seed"]))
    mesh = pd.read_csv(root / data_cfg["reports_csv"], dtype={"uid": str}).fillna("").set_index("uid")["MeSH"]
    df = df[df["split"] == split].assign(labels=lambda d: d["study_id"].map(mesh).map(headings))
    return df[df["labels"].map(bool)].sort_values("study_id").reset_index(drop=True)  # unlabelled: unknown


def sample_cases(df: pd.DataFrame, findings: dict, n: int, min_n: int, seed: int) -> tuple[list[dict], dict[str, int]]:
    """Equal positives and negatives per finding. Returns (cases, {skipped finding: positives found}).

    Half of the negatives are abnormal in some other way. With only normal X-rays as negatives, a
    model that merely tells sick from healthy would look as if it could recognise the finding.
    """
    rng = random.Random(seed)
    cases, skipped = [], {}
    for finding, spec in findings.items():
        wanted = {m.lower() for m in spec["mesh"]}
        has = df["labels"].map(lambda labels, w=wanted: bool(labels & w))
        normal = df["labels"].map(lambda labels: labels == {"normal"})
        pos = df[has].to_dict("records")
        other = df[~has & ~normal].to_dict("records")
        clean = df[~has & normal].to_dict("records")
        k = min(n, len(pos), len(other) + len(clean))
        if k < min_n:
            skipped[finding] = len(pos)
            continue
        n_other = min(len(other), max(k // 2, k - len(clean)))
        negatives = rng.sample(other, n_other) + rng.sample(clean, k - n_other)
        for label, rows in ((1, rng.sample(pos, k)), (0, negatives)):
            cases += [{"study_id": r["study_id"], "image": r["image"], "finding": finding, "label": label}
                      for r in rows]
    return cases, skipped


def parse_yes_no(text: str) -> int | None:
    """First yes/no in the answer; None when it gave neither."""
    match = re.search(r"\b(yes|no)\b", text.lower())
    return None if match is None else int(match.group(1) == "yes")


def score(labels: list[int], answers: list[int | None]) -> dict:
    """Balanced accuracy with a 95% margin. An answer that is neither yes nor no counts as wrong."""
    pos = [a == 1 for y, a in zip(labels, answers, strict=True) if y == 1]
    neg = [a == 0 for y, a in zip(labels, answers, strict=True) if y == 0]
    sens, spec = sum(pos) / len(pos), sum(neg) / len(neg)
    margin = 1.96 * ((sens * (1 - sens) / len(pos) + spec * (1 - spec) / len(neg)) / 4) ** 0.5
    return {"balanced_accuracy": round((sens + spec) / 2, 3), "margin_95": round(margin, 3),
            "sensitivity": round(sens, 3), "specificity": round(spec, 3),
            "n": len(labels), "unclear": sum(a is None for a in answers)}


def auc(labels: list[int], scores: list[float]) -> float:
    """Chance that a random X-ray with the finding scores above one without it (ties count half).
    0.5 = no better than guessing, 1.0 = perfect ranking, whatever cut-off is used."""
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def open_conversation(ask, questions: list[str], language: str | None, translate) -> list[dict]:
    """Ask the questions in one conversation. Other languages get both routes side by side:
    English answer then translation, and a direct answer in the language of the question."""
    history, turns = [], []
    for question in questions:
        history.append({"role": "user", "text": question})
        english = ask(history)
        turn = {"question": question, "english": english}
        if language:
            turn["translated"] = translate(english, language)
            turn["direct"] = ask(history, f"Answer in {language}.")
        turns.append(turn)
        history.append({"role": "assistant", "text": english or "(no answer)"})
    return turns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "chat.yaml")
    ap.add_argument("--vlm-config", type=Path, default=ROOT / "configs" / "vlm.yaml")
    ap.add_argument("--data-root", type=Path, help="folder with the IU X-ray CSVs (default: configs/data.yaml)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "chat_eval")
    ap.add_argument("--model", help="override model_id")
    ap.add_argument("--n-per-class", type=int, help="override eval.n_per_class")
    ap.add_argument("--split", help="override eval.split (train to fit cut-offs, validate to check them)")
    ap.add_argument("--yes-no-only", action="store_true", help="skip the open questions")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cfg, vlm = load_config(args.config), load_config(args.vlm_config)
    data_cfg = load_config(ROOT / "configs" / "data.yaml")["iu_xray"]
    ev = cfg["eval"]
    ev["split"] = args.split or ev["split"]
    n = 1 if args.debug else args.n_per_class or ev["n_per_class"]
    root = args.data_root or Path(data_cfg["root"]).expanduser()
    df = load_studies(root, data_cfg, ev["split"])
    cases, skipped = sample_cases(df, ev["findings"], n, min(n, ev["min_per_class"]), ev["seed"])
    print(f"{len(df)} labelled studies in split '{ev['split']}'; {len(cases)} yes/no questions")
    for finding, count in skipped.items():
        print(f"  skipped {finding}: only {count} X-rays with it")
    if not cases:
        raise SystemExit("no finding has enough X-rays: check --data-root and the mesh names in configs/chat.yaml")

    model, processor = load_vlm(args.model or vlm["model_id"], "float32" if args.debug else vlm["dtype"],
                                vlm["load_in_4bit"] and not args.debug, "cpu" if args.debug else None,
                                None if args.debug else vlm["device_map"], vlm["max_memory"], vlm["image_tokens"])
    system = load_template(cfg["prompt"], ROOT / vlm["prompt_dir"])
    max_new = 8 if args.debug else cfg["max_new_tokens"]
    blank = Image.new("RGB", (896, 896), "black")
    args.out.mkdir(parents=True, exist_ok=True)

    def open_image(case: dict) -> Image.Image:
        return Image.open(root / data_cfg["images_dir"] / Path(case["image"]).name).convert("RGB")

    def question(finding: str, image: Image.Image) -> list[dict]:
        history = [{"role": "user", "text": ev["findings"][finding]["question"]}]
        return build_chat_messages(history, [(CAPTION, image)], system, 1, YES_NO)

    def p_yes(messages: list[dict]) -> float:
        return yes_probability(model, processor, messages, ev["yes_words"], ev["no_words"])

    # 1. Yes/no on real X-rays, with the DenseNet on the same images
    start = time.time()
    texts: list[str] = []
    for i in range(0, len(cases), ev["batch_size"]):
        chunk = cases[i:i + ev["batch_size"]]
        msgs = [question(c["finding"], open_image(c)) for c in chunk]
        texts += generate(model, processor, msgs, ev["yes_no_tokens"])
        for case, m in zip(chunk, msgs, strict=True):
            case["p_yes"] = round(p_yes(m), 6)  # fine steps: useful cut-offs lie close to 1
        print(f"  yes/no {len(texts)}/{len(cases)}  ({(time.time() - start) / len(texts):.1f} s each)", flush=True)
    for case, text in zip(cases, texts, strict=True):
        densenet = predict(root / data_cfg["images_dir"] / Path(case["image"]).name)[
            ev["findings"][case["finding"]]["classifier"]]
        case.update(text=text.strip(), vlm=int(case["p_yes"] >= 0.5), vlm_text=parse_yes_no(text),
                    densenet_score=round(float(densenet), 4), densenet=int(densenet >= 0.5))
    table = pd.DataFrame(cases)
    table.to_csv(args.out / "yes_no.csv", index=False)

    # 2. The same questions about a blank image
    names = list(dict.fromkeys(c["finding"] for c in cases))
    blanks = {f: {"p_yes": round(p_yes(question(f, blank)), 4),
                  "text": generate(model, processor, [question(f, blank)], ev["yes_no_tokens"])[0].strip()}
              for f in names}

    def scores(rows: list[dict]) -> dict:
        y = [r["label"] for r in rows]
        return {"medgemma": {**score(y, [r["vlm"] for r in rows]), "auc": auc(y, [r["p_yes"] for r in rows])},
                "medgemma_free_text": score(y, [r["vlm_text"] for r in rows]),
                "densenet": {**score(y, [r["densenet"] for r in rows]), "auc": auc(y, [r["densenet_score"] for r in rows])}}

    results = {"model": args.model or vlm["model_id"], "image_tokens": vlm["image_tokens"], "split": ev["split"],
               "skipped": skipped,
               "overall": scores(cases),
               "findings": {f: {**scores([c for c in cases if c["finding"] == f]), "blank_image": blanks[f]}
                            for f in names}}
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # 3. Open questions for a person to read
    reports = pd.read_csv(root / data_cfg["reports_csv"], dtype={"uid": str}).fillna("").set_index("uid")
    abnormal = [c for c in cases if c["label"] == 1]
    picked = random.Random(ev["seed"]).sample(abnormal, len(abnormal))
    lines = ["# Open answers", "", f"Model: {results['model']}. AI output, not a diagnosis.", ""]
    for lang, count in ({} if args.yes_no_only else ev["open_cases"]).items():
        for case in picked[:1 if args.debug else count]:
            image = open_image(case)

            def ask(history: list[dict], instruction: str = "Answer in English.", image: Image.Image = image) -> str:
                return answer(model, processor,
                              build_chat_messages(history, [(CAPTION, image)], system, cfg["max_turns"], instruction),
                              max_new, cfg["thinking_markers"])

            turns = open_conversation(
                ask, ev["open_questions"][lang], cfg["languages"].get(lang),
                lambda text, language: answer(model, processor, translation_messages(text, language), max_new, cfg["thinking_markers"]))
            report = reports.loc[case["study_id"]]
            lines += [f"## {lang}: study {case['study_id']}", "",
                      f"**Radiologist report:** {report['findings']} {report['impression']}", ""]
            for t in turns:
                lines.append(f"**Q: {t['question']}**")
                lines += [f"- {key}: {' '.join(t[key].split())}" for key in ("english", "translated", "direct") if key in t]
                lines.append("")
            (args.out / "open_answers.md").write_text("\n".join(lines))  # saved as it goes: sessions can end
            print(f"  open questions: {lang} study {case['study_id']} done", flush=True)
    if not args.yes_no_only:
        first = ev["open_questions"]["en"][0]
        seen = answer(model, processor, build_chat_messages([{"role": "user", "text": first}], [(CAPTION, blank)], system, 1),
                      max_new, cfg["thinking_markers"])
        lines += ["## Blank image", "", f"**Q: {first}**", f"- english: {' '.join(seen.split())}", ""]
        (args.out / "open_answers.md").write_text("\n".join(lines))

    print(f"\n{'':17s} {'MedGemma: accuracy':>20s} {'AUC':>5s} {'free text':>10s} {'unclear':>8s}"
          f" | {'DenseNet: accuracy':>20s} {'AUC':>5s} | blank image: P(yes)")
    for name, s in [*results["findings"].items(), ("OVERALL", results["overall"])]:
        m, f, d = s["medgemma"], s["medgemma_free_text"], s["densenet"]
        blank = f"{s['blank_image']['p_yes']:.2f}" if "blank_image" in s else ""
        print(f"{name:17s} {m['balanced_accuracy']:>11.2f} +/- {m['margin_95']:.2f} {m['auc']:>5.2f}"
              f" {f['balanced_accuracy']:>10.2f} {f['unclear']:>4d}/{f['n']:<3d}"
              f" | {d['balanced_accuracy']:>11.2f} +/- {d['margin_95']:.2f} {d['auc']:>5.2f} | {blank}")
    print("Accuracy and AUC: 0.50 = not using the image at all. DenseNet was trained on data that includes this dataset, "
          "so its score is optimistic.")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
