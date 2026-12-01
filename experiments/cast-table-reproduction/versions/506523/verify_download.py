"""Verify a downloaded SLAKE comparison archive without needing NAS or labels."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from collections import Counter


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(path):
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
    paired = appendix or paper
    count = (239 if paired else 1061) if report["phase"] == "full" else 8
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
    expected_types = {"CLOSED": 126, "OPEN": 113} if paired else {"CLOSED": 416, "OPEN": 645}
    expected_images = 91 if paired else 96
    if report["phase"] == "full" and (Counter(row["answer_type"] for row in rows) != expected_types
                                      or len({r["image_sha256"] for r in rows}) != expected_images):
        raise ValueError("Unexpected SLAKE cohort")
    if appendix and (report["reference"]["job"] != "505190" or report["cohort"]["reused_control"] != len(outputs)
                     or any(set(r["reference"]) != methods for r in rows)):
        raise ValueError("Appendix control coverage differs")
    if paper:
        expected_reuse = {(m, sid) for m in ("VCD", "DoLA") for sid in ids}
        actual_reuse = {(r["method"], r["sample_id"]) for r in outputs if r["reused"]}
        if (report["reference"]["job"] != "505598" or report["arcd_reference"]["job"] != "505190"
                or actual_reuse != expected_reuse or len(actual_reuse) != report["cohort"]["reused_outputs"]
                or any(r["job_id"] != "505598" for r in outputs if r["reused"])
                or any(set(r["reference"]) != methods for r in rows)):
            raise ValueError("Paper experiment predecessor or reuse coverage differs")
        if any(r["evidence"].get("beam_length") != "prompt_and_answer_without_eos"
               for r in outputs if r["method"] == "OPERA"):
            raise ValueError("OPERA beam evidence missing")
        arcd = [r["evidence"] for r in outputs if r["method"] == "ARCD"]
        if (sum(e["roi_tokens"] == 0 for e in arcd) != report["cohort"]["arcd_empty_visual_roi"]
                or any(e["roi_tokens"] < 0 or not re.fullmatch(r"[0-9a-f]{64}", e["annotation_sha256"])
                for e in arcd)
                or (report["phase"] == "full"
                    and Counter(e["roi_source"] for e in arcd) != report["sample"]["roi_counts"])):
            raise ValueError("ARCD public visual ROI verification failed")
    if sum(r["reused"] for r in outputs if r["method"] == "CAST") != report["cohort"]["reused_cast"]:
        raise ValueError("CAST reuse count differs")
    if report["cohort"]["missing"] or report["cohort"]["duplicate"] or report["cohort"]["failed"]:
        raise ValueError("Report has unverified outputs")
    import numpy as np
    all_images = sorted({row["image_sha256"] for row in rows})
    image_index = {v: i for i, v in enumerate(all_images)}
    draws = np.random.default_rng(20261127).integers(len(all_images), size=(10000, len(all_images)))
    for typ, stats in report["scores"].items():
        cohort = [row for row in rows if row["answer_type"] == typ]
        for method, score in stats["scores"].items():
            reproduced = sum(row["scores"][method] for row in cohort) / len(cohort) * 100
            if abs(reproduced - score) > 1e-10:
                raise ValueError("Report metric differs from paired scores")
        index = np.array([image_index[r["image_sha256"]] for r in cohort])
        denom = np.bincount(index, minlength=len(all_images))[draws].sum(-1)
        ok = denom > 0
        contrasts = stats["paired_contrasts"] if paired else stats["baseline_minus_cast"]
        for method, estimate in contrasts.items():
            reference = [row["reference"][method] if paired else row["scores"]["CAST"] for row in cohort]
            if paired and abs(100 * sum(reference) / len(reference) - stats["reference_scores"][method]) > 1e-10:
                raise ValueError("Control metric differs from paired scores")
            delta = np.array([r["scores"][method] for r in cohort]) - reference
            cluster_sum = np.bincount(index, weights=delta, minlength=len(all_images))
            intervals = np.percentile(100 * cluster_sum[draws[ok]].sum(-1) / denom[ok], [2.5, 97.5])
            if not np.allclose(intervals, estimate["ci95_pp"], atol=1e-10, rtol=0) or abs(100 * delta.mean() - estimate["delta_pp"]) > 1e-10:
                raise ValueError("Paired estimate differs from archived scores")
    print("LOCAL_VERIFIED", report["phase"], report["job"], len(outputs), "outputs", checksum)
    print(table)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
