"""Re-score four paper baselines using the same frozen SLAKE questions."""
from collections import Counter
from functools import cache
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import appendix_protocol as appendix
import experiment as exp

METHODS = ("VCD", "DoLA", "OPERA", "ARCD")
REUSED = ("VCD", "DoLA")
PAPER = {"VCD": (61.42, 40.16), "DoLA": (59.84, 47.24),
         "OPERA": (65.35, 36.22), "ARCD": (65.87, 44.54)}
BEAM_LENGTH = "prompt_and_answer_without_eos"
NOTES = {
    **appendix.PARAMETER_NOTES,
    "VCD_T_250": "250 is an index in the official 1000-step schedule.",
    "OPERA": "Appendix settings, original OPERA beam denominator and two-forward rollback; shared Phi KV prefix.",
    "ARCD": "Public whole/merge boxes and match masks; visual guidance only. No object-name text annotations.",
    "cohort": "239 matched official English test questions, 126 CLOSED and 113 OPEN; original SLAKE labels."
}


def method_settings():
    from decoders import SETTINGS

    methods = appendix.method_settings()
    methods["OPERA"] = {**methods["OPERA"], "beam_length": BEAM_LENGTH}
    methods["ARCD"] = {**SETTINGS["ARCD"], "roi": "ARCD public visual annotations"}
    return methods


def check_settings(plan, method, sid, trace):
    if method == "ARCD":
        annotation = plan["annotations"][sid]
        exp.need(trace["annotation_sha256"] == exp.digest(annotation)
                 and trace["roi_source"] == annotation["source"] and trace["roi_tokens"] >= 0,
                 "ARCD annotation provenance differs: " + sid)
    else:
        appendix.check_settings(method, trace, plan["methods"][method])
        if method == "OPERA":
            exp.need(trace["beam_length"] == BEAM_LENGTH, "OPERA original beam denominator is missing")


@cache
def read_prior(root, report_sha, output_sha, scores_sha):
    for name, expected in (("report.json", report_sha), ("outputs.json", output_sha),
                           ("paired-scores.json", scores_sha)):
        exp.need(exp.sha(root / name) == expected, "Archived output or evidence changed: " + str(root / name))
    report = exp.read(root / "report.json")
    rows = exp.read(root / "outputs.json")
    paired = exp.read(root / "paired-scores.json")
    outputs = {(row["method"], row["sample_id"]): row for row in rows}
    scores = {row["sample_id"]: row for row in paired}
    exp.need(report["status"] == "SLAKE_VERIFIED" and report["phase"] == "full"
             and report["job"] == root.name and len(rows) == len(outputs) == report["cohort"]["complete"]
             and len(paired) == len(scores), "Invalid predecessor experiment: " + str(root))
    return report, outputs, scores


def prior(reference):
    return read_prior(exp.LOGS / reference["job"], reference["report_sha256"],
                      reference["outputs.json"], reference["paired-scores.json"])


def read_mask(archive, annotation):
    from PIL import Image

    raw = archive.read(annotation["mask"])
    exp.need(sha256(raw).hexdigest() == annotation["mask_sha256"], "ARCD source mask changed")
    image = Image.open(BytesIO(raw)).convert("L")
    exp.need(list(image.size) == annotation["size"] and image.histogram()[annotation["mask_value"]] > 0,
             "ARCD annotation mask lacks the selected region")
    return image


def annotation_inputs(processor, api, base, case, evidence, annotation):
    import numpy as np
    from PIL import Image
    import torch

    image = Image.open(exp.cast_full.FIXTURE / case["portable_image"]).convert("RGB")
    exp.need(list(image.size) == annotation["size"], "ARCD annotated image size differs")
    attr = annotation["source"]
    mask = None
    if attr == "match":
        with ZipFile(exp.HERE / "paper_roi.zip") as archive:
            mask = np.array(read_mask(archive, annotation))
    prompt = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": "<|image_1|>\n" + case["question"]}],
        tokenize=False, add_generation_prompt=True)
    data = processor(text=prompt, images=[image], images_mask=[mask],
                     bboxes=[annotation["bbox"]], mask_values=[annotation.get("mask_value", 0)],
                     attribute=[attr], qs_highlighted_parts=[], return_tensors="pt")
    parts = api.v.insert_separator(data["prompt_chunks"], data["image_ids_pad"])
    highlights = api.v.insert_separator(data["highlight_attention_mask"],
                                         api.v.bbox_sequence(data["bbox_attention_mask"]).tolist())
    ids = torch.tensor([[x for part in parts for x in part]], dtype=torch.long)
    marked = torch.tensor([[x for part in highlights for x in part]], dtype=torch.bool)
    pixels, sizes = data["pixel_values"], data["image_sizes"]
    exp.need(ids.shape == marked.shape
             and all(base.tensor_sha(value) == evidence[name] for name, value in
                     (("ids_sha256", ids), ("pixels_sha256", pixels), ("sizes_sha256", sizes))),
             "Annotated run changed the original model inputs: " + case["id"])
    weights = torch.where(marked & (ids < 0), 0.01, 3.0)
    return SimpleNamespace(ids=ids, pixels=pixels, sizes=sizes, weights=weights)


def prepare():
    spec = exp.read(exp.HERE / "paper_subset.json")
    subset = exp.read(exp.HERE / "appendix_subset.json")
    selected, annotations, pilot = subset["cases"], spec["annotations"], spec["pilot_ids"]
    reference, arcd_reference = spec["reference"], subset["reference"]
    primary, outputs, previous = prior(reference)
    arcd_report, arcd_outputs, arcd_scores = prior(arcd_reference)
    old = exp.old_plan()
    sources = exp.source_identity("paper")
    settings = method_settings()
    exp.need(set(selected) == set(annotations) == set(previous) and len(selected) == 239
             and Counter(r["answer_type"] for r in selected.values()) == appendix.COHORT
             and len({r["image_sha256"] for r in selected.values()}) == 91
             and len(set(pilot)) == 8 and set(pilot) <= selected.keys()
             and Counter(selected[s]["answer_type"] for s in pilot) == {"CLOSED": 4, "OPEN": 4}
             and {annotations[s]["source"] for s in pilot} == {"whole", "merge", "match"},
             "Unexpected paper cohort or pilot")
    exp.need(primary["protocol"] == "appendix" and primary["plan"] == reference["plan"]
             and arcd_report["plan"] == arcd_reference["plan"]
             and old["sha256"] == primary["spatial_plan"] == arcd_report["spatial_plan"]
             and old["input_manifest"] == primary["fixture"] == arcd_report["fixture"]
             and primary["sources"]["spatial"] == sources["spatial"] == arcd_report["sources"]["spatial"]
             and primary["sources"]["comparison"]["decoders.py"] == sources["comparison"]["decoders.py"]
             and primary["conditions"] == appendix.method_settings()
             and primary["eos"] == arcd_report["eos"] == exp.EOS
             and primary["cap"] == arcd_report["cap"] == exp.CAP,
             "Predecessor fixtures or generation contract differ")
    exp.need(exp.sha(exp.cast_full.FIXTURE / exp.cast_full.LABELS) == old["labels_sha256"],
             "Frozen evaluation labels changed")
    checkpoints = exp.checkpoint_identity(full_hash=True)
    exp.need(checkpoints == primary["checkpoints"] == arcd_report["checkpoints"], "Model or LoRA differs")
    environments = {m: (arcd_report if m == "ARCD" else primary)["environments"][m] for m in METHODS}
    exp.need(all(len(values) == 1 for values in environments.values()), "Multiple prior runtimes")
    environments = {m: values[0] for m, values in environments.items()}

    with ZipFile(exp.HERE / "paper_roi.zip") as masks:
        need_members = {a["mask"] for a in annotations.values() if a["source"] == "match"}
        exp.need(len(masks.namelist()) == len(need_members) and set(masks.namelist()) == need_members,
                 "ARCD mask package coverage differs")
        for sid, identity in selected.items():
            _, evidence = exp.validate_input(old["cases"][sid])
            for field, value in identity.items():
                exp.need(old["cases"][sid]["case"][field] == previous[sid][field] == arcd_scores[sid][field] == value,
                         "Frozen question identity differs: " + sid)
            for m in METHODS:
                entry = (arcd_outputs if m == "ARCD" else outputs)[m, sid]
                exp.validate_result(entry, m, sid, exp.verify_trace)
                exp.need(entry["input_sha256"] == exp.digest(evidence) and entry["environment"] == environments[m],
                         "Predecessor input or runtime differs: " + sid)
            if annotations[sid]["source"] == "match":
                read_mask(masks, annotations[sid])

    plan = dict(protocol="paper", sources=sources, parent=exp.PARENT, spatial_plan=old["sha256"],
                fixture=primary["fixture"], labels=old["labels_sha256"], case_ids=sorted(selected),
                pilot_ids=pilot, annotations=annotations, checkpoints=checkpoints, eos=exp.EOS, cap=exp.CAP,
                methods=settings, reference={**reference, "environments": environments},
                arcd_reference=arcd_reference, reuse={"outputs": {}}, parameter_notes=NOTES,
                sample={"questions": 239, "images": 91,
                        **{k: spec[k] for k in ("roi_counts", "official_slake_sha256", "public_annotation_sha256")}})
    identity = exp.digest(plan)
    exp.immutable(exp.STATE / "plan.json", {**plan, "sha256": identity})
    print("PAPER_PREPARED", identity, "questions", len(selected), "ROI", spec["roi_counts"],
          "reused", len(REUSED) * len(selected), "pilot", len(pilot), flush=True)


def score(plan, phase):
    _, previous, paired = prior(plan["reference"])
    _, arcd_previous, arcd_paired = prior(plan["arcd_reference"])
    path = exp.cast_full.FIXTURE / exp.cast_full.LABELS
    exp.need(exp.sha(path) == plan["labels"], "Official evaluation labels changed")
    labels = exp.read(path)
    ids = plan["pilot_ids"] if phase == "pilot" else plan["case_ids"]
    rows, outputs, missing = [], [], []
    for sid in ids:
        case = paired[sid]
        typ = case["answer_type"]
        answer = labels[sid]["answer"]
        if isinstance(answer, list):
            answer = answer[0]
        row = dict(sample_id=sid, answer_type=typ, image_sha256=case["image_sha256"],
                   scores={}, reference={}, changed_tokens={})
        for method in METHODS:
            prev = (arcd_previous if method == "ARCD" else previous)[method, sid]
            control = (arcd_paired[sid] if method == "ARCD" else case)["scores"][method]
            reused = method in REUSED
            if reused:
                result, job = prev, plan["reference"]["job"]
            else:
                found = exp.output(plan, method, sid)
                if found is None:
                    missing.append((method, sid))
                    continue
                result, job = found
            exp.need(result["input_sha256"] == prev["input_sha256"]
                     and result["environment"] == prev["environment"]
                     and exp.metric(prev["prediction"], answer, typ) == control,
                     "Paper comparison control differs: " + method + "/" + sid)
            check_settings(plan, method, sid, result["evidence"])
            row["scores"][method] = exp.metric(result["prediction"], answer, typ)
            row["reference"][method] = control
            row["changed_tokens"][method] = result["ids"] != prev["ids"]
            outputs.append({**result, "job_id": job, "reused": reused})
        rows.append(row)
    expected = {(m, sid) for m in METHODS if m not in REUSED for sid in plan["case_ids"]}
    unexpected = [(p.parent.name, p.stem) for p in (exp.STATE / "completed").glob("*/*.json")
                  if (p.parent.name, p.stem) not in expected]
    exp.need(not missing and not unexpected, "Missing or unexpected paper results: " + str([missing, unexpected]))
    return (dict(expected=len(ids) * len(METHODS), complete=len(outputs),
                 per_method=dict(Counter(r["method"] for r in outputs)), missing=missing,
                 duplicate=len(outputs) - len({(r["method"], r["sample_id"]) for r in outputs}),
                 reused_cast=0, reused_outputs=len(ids) * len(REUSED),
                 arcd_empty_visual_roi=sum(r["evidence"]["roi_tokens"] == 0 for r in outputs
                                           if r["method"] == "ARCD")), rows, outputs, [])


def render(report):
    lines = ["| 방법 | CLOSED | CAST 논문 CLOSED | Δ 이전 CLOSED %p [95% CI] | OPEN | CAST 논문 OPEN | Δ 이전 OPEN %p [95% CI] | 실행 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for method in METHODS:
        cells = [method]
        for idx, typ in enumerate(appendix.COHORT):
            data = report["scores"][typ]
            diff = data["paired_contrasts"][method]
            lo, hi = diff["ci95_pp"]
            cells.extend([f'{data["scores"][method]:.2f}', f"{PAPER[method][idx]:.2f}",
                          f'{diff["delta_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]'])
        cells.append("505598 재사용" if method in REUSED else
                     ("원본 빔 점수" if method == "OPERA" else "공개 시각 ROI"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
