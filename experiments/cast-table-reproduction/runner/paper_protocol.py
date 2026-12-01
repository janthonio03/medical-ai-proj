"""Compare four paper baselines on the full frozen SLAKE English test."""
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
    "cohort": "Full official English test, 1061 questions; original SLAKE labels."
}


def method_settings():
    from decoders import SETTINGS

    methods = appendix.method_settings()
    methods["OPERA"] = {**methods["OPERA"], "beam_length": BEAM_LENGTH}
    methods["ARCD"] = {**SETTINGS["ARCD"], "roi": "ARCD public visual annotations"}
    return methods


def check_settings(plan, method, sid, trace, *, legacy_subset=False):
    if method == "ARCD":
        annotation = plan["annotations"][sid]
        expected = plan["subset_annotation_sha256"][sid] if legacy_subset else exp.digest(annotation)
        exp.need(trace["annotation_sha256"] == expected
                 and trace["roi_source"] == annotation["source"]
                 and (legacy_subset or trace["roi_rule"] == annotation["roi_rule"])
                 and trace["roi_tokens"] >= 0, "ARCD annotation provenance differs: " + sid)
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
    if "mask" in annotation:
        with ZipFile(exp.HERE / "paper_roi.zip") as archive:
            mask = np.array(read_mask(archive, annotation))
    elif attr == "match":
        attr = "merge"  # Same public box rasterization when the mask label is ambiguous.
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


def subset_reference():
    receipt = exp.read(exp.HERE / "paper_506523.json")
    job = receipt["job"]
    exp.need(job == "506523", "Unexpected subset job ID")
    root = exp.LOGS / job
    report = exp.read(root / "report.json")
    exp.need(report["sources"]["comparison"] == receipt["comparison_sources"],
             "Job 506523 did not run the verified subset package")
    return {"job": job, "report_sha256": exp.sha(root / "report.json"), **report["files"]}


def is_reused(plan, method, sid):
    return method in METHODS and sid in plan["reused_ids"]


def check_previous_full():
    # Existing full submissions should be finished in their original work directory.
    older = exp.HERE.parent / "slake-decoding-paper-full" / "state"
    exp.need(not list((older / "jobs" / "full").glob("*.json"))
             and not (older / "sbatch-in-flight.json").exists(),
             "An earlier full submission exists in slake-decoding-paper-full; check its status first")


def prepare():
    check_previous_full()
    spec = exp.read(exp.HERE / "paper_subset.json")
    subset = exp.read(exp.HERE / "appendix_subset.json")
    selected, annotations, pilot = spec["cases"], spec["annotations"], spec["pilot_ids"]
    previous_summary, previous, prior_scores = prior(subset["reference"])
    appendix_summary, archived, appendix_scores = prior(spec["reference"])
    reuse_subset = subset_reference()
    subset_summary, subset_outputs, subset_scores = prior(reuse_subset)
    old = exp.old_plan()
    sources = exp.source_identity("paper_full")
    settings = method_settings()
    reused_ids = sorted(subset["cases"])
    historical = exp.read(exp.HERE / "paper_506523.json")["annotations"]
    exp.need(set(historical) == set(reused_ids), "Job 506523 annotation coverage differs")
    # Keep the original numeric representation for the recorded hash. Compare geometry separately.
    subset_annotation_sha256 = {}
    for sid, legacy in historical.items():
        current = {k: v for k, v in annotations[sid].items() if k != "roi_rule"}
        exp.need(current == legacy, "Job 506523 and full-test ROI differ: " + sid)
        subset_annotation_sha256[sid] = exp.digest(legacy)
    validation = dict(annotations=annotations, methods=settings, subset_annotation_sha256=subset_annotation_sha256)
    exp.need(set(selected) == set(annotations) == set(prior_scores) == set(old["cases"])
             and Counter(r["answer_type"] for r in selected.values()) == exp.COHORT
             and len({r["image_sha256"] for r in selected.values()}) == 96
             and set(reused_ids) == set(appendix_scores) == set(subset_scores) and len(reused_ids) == 239
             and len(set(pilot)) == 8 and set(pilot) <= selected.keys()
             and not set(pilot) & set(reused_ids)
             and Counter(selected[s]["answer_type"] for s in pilot) == {"CLOSED": 4, "OPEN": 4}
             and {annotations[s]["roi_rule"] for s in pilot} == set(spec["roi_rule_counts"]),
             "Unexpected full-test paper cohort or pilot")
    exp.need(appendix_summary["protocol"] == "appendix" and appendix_summary["plan"] == spec["reference"]["plan"]
             and previous_summary["plan"] == subset["reference"]["plan"]
             and old["sha256"] == appendix_summary["spatial_plan"] == previous_summary["spatial_plan"]
             and old["input_manifest"] == appendix_summary["fixture"] == previous_summary["fixture"]
             and appendix_summary["sources"]["spatial"] == sources["spatial"] == previous_summary["sources"]["spatial"]
             and appendix_summary["sources"]["comparison"]["decoders.py"] == sources["comparison"]["decoders.py"]
             and appendix_summary["conditions"] == appendix.method_settings()
             and appendix_summary["eos"] == previous_summary["eos"] == exp.EOS
             and appendix_summary["cap"] == previous_summary["cap"] == exp.CAP,
             "Predecessor fixtures or generation contract differ")
    coverage = subset_summary["cohort"]
    exp.need(subset_summary["protocol"] == "paper" and coverage["complete"] == 956
             and coverage["per_method"] == {m: 239 for m in METHODS}
             and coverage["reused_outputs"] == 478 and coverage["arcd_empty_visual_roi"] == 2
             and not (coverage["missing"] or coverage["duplicate"] or coverage["failed"])
             and set(subset_outputs) == {(m, sid) for m in METHODS for sid in reused_ids}
             and subset_summary["fixture"] == previous_summary["fixture"]
             and subset_summary["spatial_plan"] == old["sha256"]
             and subset_summary["sources"]["spatial"] == sources["spatial"]
             and all(subset_summary["sources"]["comparison"][f] == sources["comparison"][f]
                     for f in ("decoders.py", "opera.py"))
             and subset_summary["conditions"] == settings
             and subset_summary["eos"] == exp.EOS and subset_summary["cap"] == exp.CAP,
             "Job 506523 cohort, input, or generation contract differs")
    exp.need(exp.sha(exp.cast_full.FIXTURE / exp.cast_full.LABELS) == old["labels_sha256"],
             "Frozen evaluation labels changed")
    checkpoints = exp.checkpoint_identity(full_hash=True)
    exp.need(checkpoints == appendix_summary["checkpoints"] == previous_summary["checkpoints"] == subset_summary["checkpoints"], "Model or LoRA differs")
    environments = {m: previous_summary["environments"][m] for m in METHODS}
    exp.need(all(len(values) == 1 for values in environments.values())
             and all(environments[m] == appendix_summary["environments"][m] for m in REUSED),
             "Predecessor runtimes differ")
    environments = {m: values[0] for m, values in environments.items()}
    reused_set = set(reused_ids)
    with ZipFile(exp.HERE / "paper_roi.zip") as masks:
        need_members = {a["mask"] for a in annotations.values() if "mask" in a}
        exp.need(len(masks.namelist()) == len(need_members) and set(masks.namelist()) == need_members,
                 "ARCD mask package coverage differs")
        checked_masks = set()
        for sid, identity in selected.items():
            _, evidence = exp.validate_input(old["cases"][sid])
            input_sha = exp.digest(evidence)
            for field, value in identity.items():
                exp.need(old["cases"][sid]["case"][field] == prior_scores[sid][field] == value,
                         "Frozen question identity differs: " + sid)
                if sid in reused_set:
                    exp.need(appendix_scores[sid][field] == subset_scores[sid][field] == value,
                             "Reuse question identity differs: " + sid)
            for m in METHODS:
                entry = previous[m, sid]
                exp.validate_result(entry, m, sid, exp.verify_trace)
                exp.need(entry["input_sha256"] == input_sha and entry["environment"] == environments[m],
                         "Predecessor input or runtime differs: " + sid)
                if sid in reused_set:
                    subset_entry = subset_outputs[m, sid]
                    exp.validate_result(subset_entry, m, sid, exp.verify_trace)
                    check_settings(validation, m, sid, subset_entry["evidence"], legacy_subset=True)
                    exp.need(subset_entry["input_sha256"] == input_sha
                             and subset_entry["environment"] == environments[m]
                             and subset_entry["reused"] == (m in REUSED),
                             "Subset output cannot be safely reused: " + m + "/" + sid)
                    if m in REUSED:
                        prior_entry = archived[m, sid]
                        exp.need(all(subset_entry[k] == prior_entry[k] for k in
                                     ("ids", "prediction", "input_sha256", "environment", "evidence"))
                                 and subset_scores[sid]["scores"][m] == appendix_scores[sid]["scores"][m],
                                 "Subset VCD/DoLA output differs from Job 505598: " + sid)
                    else:
                        exp.need(subset_entry["plan"] == subset_summary["plan"],
                                 "Subset worker result belongs to another plan: " + m + "/" + sid)
            annotation = annotations[sid]
            if "mask" in annotation:
                identity = annotation["mask"], annotation["mask_sha256"], annotation["mask_value"]
                if identity not in checked_masks:
                    read_mask(masks, annotation)
                    checked_masks.add(identity)

    plan = dict(protocol="paper_full", sources=sources, parent=exp.PARENT, spatial_plan=old["sha256"],
                fixture=previous_summary["fixture"], labels=old["labels_sha256"], case_ids=sorted(selected),
                pilot_ids=pilot, annotations=annotations, checkpoints=checkpoints, eos=exp.EOS, cap=exp.CAP,
                methods=settings, reference={**subset["reference"], "environments": environments},
                appendix_reference=spec["reference"], subset_reference=reuse_subset,
                subset_annotation_sha256=subset_annotation_sha256, reused_ids=reused_ids, reuse={"outputs": {}},
                parameter_notes=NOTES,
                sample={"questions": len(selected), "images": 96,
                        **{k: spec[k] for k in ("roi_counts", "roi_rule_counts", "official_slake_sha256",
                                                "public_annotation_sha256")}})
    identity = exp.digest(plan)
    exp.immutable(exp.STATE / "plan.json", {**plan, "sha256": identity})
    print("PAPER_FULL_PREPARED", identity, "questions", len(selected), "ROI", spec["roi_rule_counts"],
          "reused", len(METHODS) * len(reused_ids), "pilot", len(pilot), flush=True)


def score(plan, phase):
    _, previous, paired = prior(plan["reference"])
    _, archived, archive_scores = prior(plan["appendix_reference"])
    _, subset_outputs, subset_scores = prior(plan["subset_reference"])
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
            prev = previous[method, sid]
            control = case["scores"][method]
            reused = is_reused(plan, method, sid)
            legacy_subset = reused and method not in REUSED
            if legacy_subset:
                result, job = subset_outputs[method, sid], plan["subset_reference"]["job"]
            elif reused:
                result, job = archived[method, sid], plan["appendix_reference"]["job"]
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
            check_settings(plan, method, sid, result["evidence"], legacy_subset=legacy_subset)
            value = exp.metric(result["prediction"], answer, typ)
            if reused:
                prior_score = (subset_scores if legacy_subset else archive_scores)[sid]["scores"][method]
                exp.need(value == prior_score, "Archived score changed")
            row["scores"][method] = value
            row["reference"][method] = control
            row["changed_tokens"][method] = result["ids"] != prev["ids"]
            if legacy_subset and method == "ARCD":
                result = {**result, "evidence": {**result["evidence"], "roi_rule": plan["annotations"][sid]["roi_rule"]}}
            outputs.append({**result, "origin_job_id": result.get("job_id", job), "job_id": job, "reused": reused})
        rows.append(row)
    expected = {(m, sid) for m in METHODS for sid in plan["case_ids"] if not is_reused(plan, m, sid)}
    unexpected = [(p.parent.name, p.stem) for p in (exp.STATE / "completed").glob("*/*.json")
                  if (p.parent.name, p.stem) not in expected]
    exp.need(not missing and not unexpected, "Missing or unexpected paper results: " + str([missing, unexpected]))
    return (dict(expected=len(ids) * len(METHODS), complete=len(outputs),
                 per_method=dict(Counter(r["method"] for r in outputs)), missing=missing,
                 duplicate=len(outputs) - len({(r["method"], r["sample_id"]) for r in outputs}),
                 reused_cast=0, reused_outputs=sum(r["reused"] for r in outputs),
                 reused_per_method=dict(Counter(r["method"] for r in outputs if r["reused"])),
                 arcd_empty_visual_roi=sum(r["evidence"]["roi_tokens"] == 0 for r in outputs
                                           if r["method"] == "ARCD")), rows, outputs, [])


def render(report):
    lines = ["| 방법 | CLOSED | CAST 논문 CLOSED | Δ 이전 CLOSED %p [95% CI] | OPEN | CAST 논문 OPEN | Δ 이전 OPEN %p [95% CI] | 실행 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for method in METHODS:
        cells = [method]
        for idx, typ in enumerate(exp.COHORT):
            data = report["scores"][typ]
            diff = data["paired_contrasts"][method]
            lo, hi = diff["ci95_pp"]
            cells.extend([f'{data["scores"][method]:.2f}', f"{PAPER[method][idx]:.2f}",
                          f'{diff["delta_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]'])
        count = report["cohort"]["reused_per_method"].get(method, 0)
        job = report["appendix_reference"]["job"] if method in REUSED else report["subset_reference"]["job"]
        cells.append(f"{job} 재사용 {count}건" if count else "신규 출력")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
