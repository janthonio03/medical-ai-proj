"""Verify a downloaded SLAKE comparison archive without needing NAS or labels."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile
from collections import Counter


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bootstrap_index(rows):
    import numpy as np

    images = sorted({row["image_sha256"] for row in rows})
    index = {image: i for i, image in enumerate(images)}
    draws = np.random.default_rng(20261127).integers(len(images), size=(10000, len(images)))
    return index, draws


def paired_interval(delta, index, draws, denom):
    import numpy as np

    valid = denom > 0
    totals = np.bincount(index, weights=delta, minlength=draws.shape[1])
    return np.percentile(100 * totals[draws[valid]].sum(-1) / denom[valid], [2.5, 97.5])


def check(path, *, show_table=True):
    receipt = path.with_name(path.name + ".sha256")
    checksum, file = receipt.read_text().strip().split(maxsplit=1)
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    if file != path.name or digest.hexdigest() != checksum:
        raise ValueError("Archive SHA-256 differs")
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        files = {m.name for m in members}
        if len(files) != len(members) or not all(m.isfile() for m in members):
            raise ValueError("Unexpected or duplicate archive members")
        manifest = archive.extractfile("SHA256SUMS").read().decode().splitlines()
        checks = {name: digest for digest, name in (row.split(maxsplit=1) for row in manifest)}
        expected = {"report.json", "paired-scores.json", "outputs.json", "table.md"}
        if len(checks) != len(manifest) or files != checks.keys() | {"SHA256SUMS"} or not expected <= files:
            raise ValueError("Incomplete checksum manifest")
        for member in checks:
            if member not in expected and not re.fullmatch(r"logs/\d+_\d+\.(?:out|err)", member):
                raise ValueError("Unexpected archive member: " + member)
            if sha(archive.extractfile(member).read()) != checks[member]:
                raise ValueError("Member SHA-256 differs: " + member)
        report = json.load(archive.extractfile("report.json"))
        rows = json.load(archive.extractfile("paired-scores.json"))
        outputs = json.load(archive.extractfile("outputs.json"))
        table = archive.extractfile("table.md").read().decode()
    if report["status"] != "SLAKE_VERIFIED" or path.name != f'slake-decoding-{report["job"]}.tar.gz':
        raise ValueError("Unexpected result report")
    if any(checks[rel] != val for rel, val in report["files"].items()):
        raise ValueError("Report member hashes differ")
    protocol = report.get("protocol")
    appendix, paper = protocol == "appendix", protocol == "paper"
    paper_full = protocol == "paper_full"
    subset = appendix or paper
    followup = protocol == "followup"
    arcd_fa2 = protocol == "arcd_fa2"
    paired = subset or paper_full or followup or arcd_fa2
    count = (239 if subset else 1061) if report["phase"] == "full" else 8
    ids = {row["sample_id"] for row in rows}
    methods = {"VCD", "DoLA", "OPERA", "ARCD", "CAST"}
    if paired:
        methods.remove("CAST")
    if appendix:
        methods.remove("ARCD")
    if arcd_fa2:
        methods = {"ARCD"}
    if followup:
        methods = {"OPERA", "ARCD"}
        if report["phase"] == "pilot":
            count = len(set().union(*report["pilot_targets"].values()))
    pairs = {(row["method"], row["sample_id"]) for row in outputs}
    if len(rows) != len(ids) or len(ids) != count or len(outputs) != count * len(methods) or len(pairs) != len(outputs):
        raise ValueError("Duplicate or missing output")
    if pairs != {(m, sid) for m in methods for sid in ids} or any(set(r["scores"]) != methods for r in rows):
        raise ValueError("Unexpected method or sample")
    expected_types = {"CLOSED": 126, "OPEN": 113} if subset else {"CLOSED": 416, "OPEN": 645}
    expected_images = 91 if subset else 96
    if report["phase"] == "full" and (Counter(row["answer_type"] for row in rows) != expected_types
                                      or len({r["image_sha256"] for r in rows}) != expected_images):
        raise ValueError("Unexpected SLAKE cohort")
    if appendix and (report["reference"]["job"] != "505190" or report["cohort"]["reused_control"] != len(outputs)
                     or any(set(r["reference"]) != methods for r in rows)):
        raise ValueError("Appendix control coverage differs")
    if paper or paper_full:
        reused_ids = ids
        if paper_full:
            eligible = set(report["reused_ids"])
            if len(eligible) != 239 or (report["phase"] == "full" and not eligible <= ids):
                raise ValueError("Missing or invalid fixed cohort for archived outputs")
            reused_ids = eligible & ids
            correct_reference = (report["reference"]["job"], report["appendix_reference"]["job"]) == ("505190", "505598")
        else:
            correct_reference = (report["arcd_reference"]["job"], report["reference"]["job"]) == ("505190", "505598")
        archive_jobs = {"VCD": "505598", "DoLA": "505598"}
        if paper_full and "subset_reference" in report:
            correct_reference = correct_reference and report["subset_reference"]["job"] == "506523"
            archive_jobs.update(OPERA="506523", ARCD="506523")
        expected_reuse = {(m, sid) for m in archive_jobs for sid in reused_ids}
        actual_reuse = {(r["method"], r["sample_id"]) for r in outputs if r["reused"]}
        if (not correct_reference or actual_reuse != expected_reuse
                or len(actual_reuse) != report["cohort"]["reused_outputs"]
                or any(r["job_id"] != archive_jobs.get(r["method"]) for r in outputs if r["reused"])
                or any(set(r["reference"]) != methods for r in rows)):
            raise ValueError("Paper experiment predecessor or reuse coverage differs")
        if any(r["evidence"].get("beam_length") != "prompt_and_answer_without_eos"
               for r in outputs if r["method"] == "OPERA"):
            raise ValueError("OPERA beam evidence missing")
        arcd = [r["evidence"] for r in outputs if r["method"] == "ARCD"]
        if (sum(e["roi_tokens"] == 0 for e in arcd) != report["cohort"]["arcd_empty_visual_roi"]
                or any(e["roi_tokens"] < 0 or not re.fullmatch(r"[0-9a-f]{64}", e["annotation_sha256"])
                       for e in arcd)):
            raise ValueError("ARCD public visual ROI evidence differs")
        if report["phase"] == "full":
            expected_roi = report["sample"]["roi_counts"]
            if Counter(e["roi_source"] for e in arcd) != expected_roi:
                raise ValueError("ARCD public visual ROI coverage differs")
            if paper_full and Counter(e["roi_rule"] for e in arcd) != report["sample"]["roi_rule_counts"]:
                raise ValueError("ARCD mask and box source coverage differs")
    if followup:
        check_followup(report, rows, outputs)
    if arcd_fa2:
        check_arcd_fa2(report, rows, outputs)
    if protocol == "cast_temporal":
        cast = report["conditions"]["CAST"]
        reused = {(r["method"], r["sample_id"]) for r in outputs if r["reused"]}
        if (report["reference"]["job"] != "506573" or report["cast_off_reference"]["job"] != "505190"
                or not cast["visual"] or not cast["temporal"] or cast["temporal_weights"] != [1.0, 0.5]
                or reused != {(m, sid) for m in methods - {"CAST"} for sid in ids}
                or len(reused) != report["cohort"]["reused_outputs"]
                or any(r["job_id"] != "506573" for r in outputs if r["reused"])
                or any(set(r["reference"]) != {"CAST"} for r in rows)):
            raise ValueError("CAST ON condition or baseline reuse differs")
        for row in outputs:
            if row["method"] == "CAST":
                e, n = row["evidence"], len(row["ids"])
                if (not e["temporal"] or e["weight"] != 0.5
                        or e["temporal_steps"] != e["cached_decode_steps"] or e["temporal_steps"] != n - 1
                        or not 0 <= e["changed_steps"] <= n - 1
                        or (n > 1 and e["changed_steps"] == 0)):
                    raise ValueError("CAST ON temporal trace differs")
    if sum(r["reused"] for r in outputs if r["method"] == "CAST") != report["cohort"]["reused_cast"]:
        raise ValueError("CAST reuse count differs")
    if report["cohort"]["missing"] or report["cohort"]["duplicate"] or report["cohort"]["failed"]:
        raise ValueError("Report has unverified outputs")
    import numpy as np
    image_index, draws = bootstrap_index(rows)
    for typ, stats in report["scores"].items():
        cohort = [row for row in rows if row["answer_type"] == typ]
        for method, score in stats["scores"].items():
            reproduced = sum(row["scores"][method] for row in cohort) / len(cohort) * 100
            if abs(reproduced - score) > 1e-10:
                raise ValueError("Report metric differs from paired scores")
        index = np.array([image_index[r["image_sha256"]] for r in cohort])
        denom = np.bincount(index, minlength=len(image_index))[draws].sum(-1)
        contrasts = stats["paired_contrasts"] if paired else stats["baseline_minus_cast"]
        for method, estimate in contrasts.items():
            reference = [row["reference"][method] if paired else row["scores"]["CAST"] for row in cohort]
            if paired and abs(100 * sum(reference) / len(reference) - stats["reference_scores"][method]) > 1e-10:
                raise ValueError("Control metric differs from paired scores")
            delta = np.array([r["scores"][method] for r in cohort]) - reference
            intervals = paired_interval(delta, index, draws, denom)
            if not np.allclose(intervals, estimate["ci95_pp"], atol=1e-10, rtol=0) or abs(100 * delta.mean() - estimate["delta_pp"]) > 1e-10:
                raise ValueError("Paired estimate differs from archived scores")
        if followup or arcd_fa2:
            compare = report["versus_cast_on"][typ]
            cast = np.array([row["cast_temporal_on"] for row in cohort])
            for method in methods:
                delta = np.array([row["scores"][method] for row in cohort]) - cast
                effect = compare["paired_contrasts"][method]
                if (abs(100 * cast.mean() - compare["reference_scores"][method]) > 1e-10
                        or abs(100 * delta.mean() - effect["delta_pp"]) > 1e-10
                        or not np.allclose(paired_interval(delta, index, draws, denom), effect["ci95_pp"],
                                           atol=1e-10, rtol=0)):
                    raise ValueError("Follow-up comparison to CAST ON differs")
        if protocol == "cast_temporal":
            effect = report["cast_on_minus_off"][typ]
            cast_on = np.array([row["scores"]["CAST"] for row in cohort])
            cast_off = np.array([row["reference"]["CAST"] for row in cohort])
            delta = cast_on - cast_off
            result = effect["paired_contrasts"]["CAST"]
            if (abs(100 * cast_on.mean() - effect["scores"]["CAST"]) > 1e-10
                    or abs(100 * cast_off.mean() - effect["reference_scores"]["CAST"]) > 1e-10
                    or abs(100 * delta.mean() - result["delta_pp"]) > 1e-10
                    or not np.allclose(paired_interval(delta, index, draws, denom),
                                       result["ci95_pp"], atol=1e-10, rtol=0)):
                raise ValueError("CAST ON-minus-OFF estimate differs")
    print("LOCAL_VERIFIED", report["phase"], report["job"], len(outputs), "outputs", checksum)
    if show_table:
        print(table)
    return report, rows, checks


def check_followup(report, rows, outputs):
    from math import isfinite

    methods = {"OPERA", "ARCD"}
    targets, pilot, controls = (report[k] for k in ("targets", "pilot_targets", "pilot_controls"))
    coverage = report["cohort"]
    ids = {r["sample_id"] for r in rows}
    pilot_ids = set().union(*pilot.values())
    if (report["reference"]["job"] != "506729"
            or set(targets) != set(pilot) or set(targets) != methods
            or {m: len(v) for m, v in targets.items()} != {"OPERA": 19, "ARCD": 11}
            or any(len(set(pilot[m])) != 4 or set(pilot[m]) != set(controls[m])
                   or not set(pilot[m]) <= targets[m].keys() for m in methods)
            or any(r["old_rollbacks"] < 3 for r in targets["OPERA"].values())
            or any(r["overlap_pixels"] != 0 or r["mask_pixels"] <= 0 or r["original_rule"] != "published_mask_label"
                   for r in targets["ARCD"].values())
            or (ids != pilot_ids if report["phase"] == "pilot" else not set().union(*targets.values()) <= ids)
            or coverage["expected"] != coverage["complete"] or coverage["complete"] != len(outputs)
            or coverage["per_method"] != {m: len(ids) for m in methods}
            or report["conditions"]["OPERA"]["rejection_history"] != "official"
            or report["conditions"]["ARCD"]["disjoint_mask"] != "public_box"
            or any(r["environment"] != report["reference"]["environments"][r["method"]] for r in outputs)):
        raise ValueError("Follow-up design, cohort or runtime differs")
    fresh = {(m, sid) for m in methods for sid in (pilot if report["phase"] == "pilot" else targets)[m]}
    reused = [r for r in outputs if r["reused"]]
    if ({(r["method"], r["sample_id"]) for r in outputs if not r["reused"]} != fresh
            or len(reused) != coverage["reused_outputs"]
            or any(r["job_id"] != "506729" for r in reused)
            or Counter(r["method"] for r in reused) != coverage["reused_per_method"]
            or Counter(m for m, _ in fresh) != coverage["new_per_method"]
            or any(set(r["reference"]) != methods or set(r["changed_tokens"]) != methods
                   or set(r["changed_predictions"]) != methods or not isfinite(r["cast_temporal_on"]) for r in rows)
            or any(r["changed_tokens"][m] or r["changed_predictions"][m] or r["scores"][m] != r["reference"][m]
                   for r in rows for m in methods if (m, r["sample_id"]) not in fresh)
            or report["changed"] != {m: {field: sum(row[field][m] for row in rows)
                                          for field in ("changed_tokens", "changed_predictions")} for m in methods}):
        raise ValueError("Follow-up result reuse or paired changes differ")
    attempts = {a["job"]: a["phase"] for a in report["attempts"]}
    summary = []
    for out in outputs:
        method, sid, evidence = out["method"], out["sample_id"], out["evidence"]
        if out["reused"]:
            continue
        in_pilot = sid in pilot[method]
        if (attempts.get(out["job_id"]) != ("pilot" if in_pilot else "full")
                or (in_pilot and evidence.get("pilot_control_sha256") != controls[method][sid])):
            raise ValueError("Follow-up pilot control or output origin differs")
        entry = dict(method=method, sample_id=sid, job=out["job_id"])
        if method == "OPERA":
            events = evidence["rollback_events"]
            if (evidence["rejection_history"] != "official" or len(events) != evidence["rollbacks"] or len(events) < 3
                    or any(not 0 <= pos < length < report["cap"] or type(seen) is not bool
                           for length, pos, seen in events)):
                raise ValueError("OPERA rollback trace differs")
            entry["rollback_events"] = events
        else:
            if evidence["roi_rule"] != "disjoint_mask_public_box" or evidence["roi_source"] != "match" or evidence["roi_tokens"] <= 0:
                raise ValueError("ARCD public box trace differs")
            entry["roi_tokens"] = evidence["roi_tokens"]
        summary.append(entry)
    if summary != report["target_results"]:
        raise ValueError("Follow-up target report differs")


def verify_followup_reference(new_path, report, rows, old_path):
    if report.get("protocol") != "followup":
        raise ValueError("Expected an ARCD/OPERA follow-up report")
    old, old_rows, old_hashes = check(old_path, show_table=False)
    with tarfile.open(old_path, "r:gz") as archive:
        original = {(r["method"], r["sample_id"]): r for r in json.load(archive.extractfile("outputs.json"))}
    with tarfile.open(new_path, "r:gz") as archive:
        outputs = json.load(archive.extractfile("outputs.json"))
    reference = report["reference"]
    if (old["job"] != "506729" or old["protocol"] != "cast_temporal" or old["phase"] != "full"
            or reference["job"] != old["job"] or reference["report_sha256"] != old_hashes["report.json"]
            or any(reference[n] != old_hashes[n] for n in ("outputs.json", "paired-scores.json"))
            or any(report[key] != old[key] for key in ("eos", "cap", "checkpoints", "fixture", "spatial_plan"))):
        raise ValueError("Follow-up archived reference identity differs")
    rollbacks = {sid: {"old_rollbacks": out["evidence"]["rollbacks"]}
                 for (method, sid), out in original.items()
                 if method == "OPERA" and out["evidence"]["rollbacks"] >= 3}
    if rollbacks != report["targets"]["OPERA"]:
        raise ValueError("Follow-up OPERA target list differs from archived rollbacks")
    by_id = {r["sample_id"]: r for r in rows}
    control = {r["sample_id"]: r for r in old_rows}
    for out in outputs:
        method, sid = key = out["method"], out["sample_id"]
        old_out, row, old_row = original[key], by_id[sid], control[sid]
        if (out["input_sha256"] != old_out["input_sha256"] or out["environment"] != old_out["environment"]
                or (out["reused"] and out != {**old_out, "job_id": old["job"], "reused": True})
                or any(row[k] != old_row[k] for k in ("answer_type", "image_sha256"))
                or row["reference"][method] != old_row["scores"][method]
                or row["cast_temporal_on"] != old_row["scores"]["CAST"]
                or row["changed_tokens"][method] != (out["ids"] != old_out["ids"])
                or row["changed_predictions"][method] != (out["prediction"] != old_out["prediction"])):
            raise ValueError("Follow-up differs from archived control: " + method + "/" + sid)
    print("FOLLOWUP_REFERENCE_VERIFIED", old["job"], "outputs", len(outputs))


def check_arcd_fa2(report, rows, outputs):
    from math import isfinite

    cov, settings = report["cohort"], report["conditions"]["ARCD"]
    fa2 = report["reference"]["environments"]["ARCD"]
    eager = report["eager_environment"]
    excluded = {"backend", "attention_class", "vision_attention_classes"}
    if (report["reference"]["job"] != "506838" or report["cast_on_reference"]["job"] != "506729"
            or eager["backend"] != "eager" or eager["attention_class"] != "Phi3Attention"
            or fa2["backend"] != "flash_attention_2" or fa2["attention_class"] != "Phi3FlashAttention2"
            or fa2["dtype"] != "torch.bfloat16" or fa2["vision_attention_classes"] != ["CLIPAttentionFA2"]
            or {k: v for k, v in eager.items() if k not in excluded}
                != {k: v for k, v in fa2.items() if k not in excluded}
            or settings["backend"] != "flash_attention_2"
            or settings["attention_bias"] != "disabled_by_public_fa2_hook_dispatch"
            or report["environments"] != {"ARCD": [fa2]}
            or report["table_1"] != {"CLOSED": 65.87, "OPEN": 44.54}
            or len(set(report["pilot_ids"])) != 8
            or (report["phase"] == "pilot" and set(report["pilot_ids"]) != {r["sample_id"] for r in rows})
            or cov["expected"] != cov["complete"] or cov["complete"] != len(outputs)
            or cov["paired_eager_controls"] != len(outputs) or cov["reused_outputs"] != 0
            or cov["per_method"] != {"ARCD": len(outputs)}):
        raise ValueError("ARCD FA2 settings or comparison coverage differs")
    if (any(set(r["reference"]) != {"ARCD"} or not isfinite(r["cast_temporal_on"]) for r in rows)
            or any(sum(row[k] for row in rows) != report["changed"][k] for k in ("changed_tokens", "changed_predictions"))
            or any(sum(o["evidence"][k] for o in outputs) != report["fa2_evidence"][k]
                   for k in ("fa2_calls", "attention_calls", "embedding_calls", "contrast_steps"))
            or sum(o["evidence"]["roi_tokens"] == 0 for o in outputs) != cov["arcd_empty_visual_roi"]):
        raise ValueError("ARCD FA2 paired scores or evidence summary differs")
    attempts = {r["job"]: r["phase"] for r in report["attempts"]}
    for out in outputs:
        evidence, n = out["evidence"], len(out["ids"])
        expected_phase = "pilot" if out["sample_id"] in report["pilot_ids"] else "full"
        if (out["environment"] != fa2 or out["reused"] or out["plan"] != report["plan"]
                or attempts.get(out["job_id"]) != expected_phase
                or not 1 <= n <= report["cap"] or report["eos"] in out["ids"][:-1]
                or (n != report["cap"] and out["ids"][-1] != report["eos"])
                or evidence["embedding_calls"] != 1 or evidence["cfg_steps"] != n
                or evidence["attention_calls"] != 0 or evidence["attention_bias"] != 0
                or evidence["fa2_kernel"] != "flash_attn_func" or evidence["fa2_calls"] != 32 * n
                or evidence["fa2_paths"] != [["native", 96, 2]]
                or not 0 <= evidence["contrast_steps"] <= n
                or (evidence["roi_tokens"] and (evidence["embedding_delta"] <= 0 or evidence["contrast_steps"] == 0))
                or (not evidence["roi_tokens"] and evidence["embedding_delta"] != 0)):
            raise ValueError("ARCD FA2 worker evidence differs: " + out["sample_id"])


def verify_arcd_eager_reference(new_path, report, rows, eager_path):
    eager, original_rows, hashes = check(eager_path, show_table=False)
    reference = report["reference"]
    if (report.get("protocol") != "arcd_fa2" or eager.get("protocol") != "followup" or eager["phase"] != "full"
            or eager["job"] != "506838" or reference["report_sha256"] != hashes["report.json"]
            or any(reference[k] != hashes[k] for k in ("outputs.json", "paired-scores.json"))
            or eager["environments"]["ARCD"] != [report["eager_environment"]]
            or any(eager["reference"][k] != v for k, v in report["cast_on_reference"].items())
            or any(eager[k] != report[k] for k in ("checkpoints", "fixture", "spatial_plan", "eos", "cap"))):
        raise ValueError("ARCD eager reference identity differs")
    with tarfile.open(eager_path, "r:gz") as archive:
        original = {r["sample_id"]: r for r in json.load(archive.extractfile("outputs.json")) if r["method"] == "ARCD"}
    with tarfile.open(new_path, "r:gz") as archive:
        outputs = json.load(archive.extractfile("outputs.json"))
    eager_scores = {r["sample_id"]: r for r in original_rows}
    paired = {r["sample_id"]: r for r in rows}
    for out in outputs:
        sid = out["sample_id"]
        old, before, current = original[sid], eager_scores[sid], paired[sid]
        if (out["input_sha256"] != old["input_sha256"]
                or any(out["evidence"][k] != old["evidence"][k] for k in ("roi_tokens", "roi_rule", "roi_source"))
                or any(current[k] != before[k] for k in ("image_sha256", "answer_type", "cast_temporal_on"))
                or current["reference"]["ARCD"] != before["scores"]["ARCD"]
                or current["changed_tokens"] != (out["ids"] != old["ids"])
                or current["changed_predictions"] != (out["prediction"] != old["prediction"])):
            raise ValueError("ARCD FA2 paired output or ROI differs: " + sid)
    print("ARCD_EAGER_REFERENCE_VERIFIED", eager["job"], "outputs", len(outputs))


def render_cast_comparison(rows, cast_rows):
    import numpy as np

    methods = ("VCD", "DoLA", "OPERA", "ARCD")
    keys = ("sample_id", "answer_type", "image_sha256")
    reference = {tuple(row[key] for key in keys): row["scores"]["CAST"] for row in cast_rows}
    if len(reference) != len(cast_rows) or set(reference) != {tuple(row[k] for k in keys) for row in rows}:
        raise ValueError("CAST question, answer type, or image does not match the full test")
    index, draws = bootstrap_index(rows)
    results = {method: [method] for method in (*methods, "CAST")}
    for typ in ("CLOSED", "OPEN"):
        group = [row for row in rows if row["answer_type"] == typ]
        ids = np.array([index[row["image_sha256"]] for row in group])
        denom = np.bincount(ids, minlength=len(index))[draws].sum(-1)
        cast = np.array([reference[tuple(row[k] for k in keys)] for row in group])
        results["CAST"].extend([f"{100 * cast.mean():.2f}", "기준"])
        for method in methods:
            values = np.array([row["scores"][method] for row in group])
            delta = values - cast
            lo, hi = paired_interval(delta, ids, draws, denom)
            results[method].extend([f"{100 * values.mean():.2f}",
                                    f"{100 * delta.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"])
    lines = ["| 방법 | CLOSED | Δ CAST CLOSED %p [95% CI] | OPEN | Δ CAST OPEN %p [95% CI] |",
             "|---|---:|---:|---:|---:|"]
    lines.extend("| " + " | ".join(results[method]) + " |" for method in (*methods, "CAST"))
    return "\n".join(lines)


def verify_cast_reference(current, original, original_hashes):
    if (current.get("protocol") != "paper_full" or current["phase"] != "full"
            or original["job"] != "505190" or original["phase"] != "full"
            or original["cast_reuse"]["job"] != "504946" or original["cohort"]["reused_cast"] != 1061
            or not original["conditions"]["CAST"]["visual"] or original["conditions"]["CAST"]["temporal"]
            or current["reference"]["job"] != original["job"]
            or current["reference"]["plan"] != original["plan"]
            or current["reference"]["report_sha256"] != original_hashes["report.json"]
            or any(current["reference"][name] != original_hashes[name]
                   for name in ("outputs.json", "paired-scores.json"))
            or any(current[k] != original[k] for k in ("fixture", "spatial_plan", "checkpoints", "eos", "cap"))):
        raise ValueError("Full-test CAST reference provenance differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--cast-reference", type=Path)
    parser.add_argument("--followup-reference", type=Path)
    parser.add_argument("--arcd-eager-reference", type=Path)
    args = parser.parse_args()
    report, rows, _ = check(args.archive)
    if args.arcd_eager_reference:
        verify_arcd_eager_reference(args.archive, report, rows, args.arcd_eager_reference)
    if args.followup_reference:
        verify_followup_reference(args.archive, report, rows, args.followup_reference)
    if args.cast_reference:
        old, old_rows, old_hashes = check(args.cast_reference, show_table=False)
        verify_cast_reference(report, old, old_hashes)
        print("SLAKE CAST visual, Temporal OFF (Job 504946, verified in Job 505190)")
        print(render_cast_comparison(rows, old_rows))
