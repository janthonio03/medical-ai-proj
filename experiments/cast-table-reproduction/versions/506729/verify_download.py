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
    paired = subset or paper_full
    count = (239 if subset else 1061) if report["phase"] == "full" else 8
    ids = {row["sample_id"] for row in rows}
    methods = {"VCD", "DoLA", "OPERA", "ARCD", "CAST"}
    if paired:
        methods.remove("CAST")
    if appendix:
        methods.remove("ARCD")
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
    args = parser.parse_args()
    report, rows, _ = check(args.archive)
    if args.cast_reference:
        old, old_rows, old_hashes = check(args.cast_reference, show_table=False)
        verify_cast_reference(report, old, old_hashes)
        print("SLAKE CAST visual, Temporal OFF (Job 504946, verified in Job 505190)")
        print(render_cast_comparison(rows, old_rows))
