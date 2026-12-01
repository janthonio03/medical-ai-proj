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
    appendix = report.get("protocol") == "appendix"
    count = (239 if appendix else 1061) if report["phase"] == "full" else 8
    ids = {row["sample_id"] for row in rows}
    methods = {"VCD", "DoLA", "OPERA"} if appendix else {"CAST", "ARCD", "OPERA", "VCD", "DoLA"}
    pairs = {(row["method"], row["sample_id"]) for row in outputs}
    if len(rows) != len(ids) or len(ids) != count or len(outputs) != count * len(methods) or len(pairs) != len(outputs):
        raise ValueError("Duplicate or missing output")
    if pairs != {(m, sid) for m in methods for sid in ids} or any(set(r["scores"]) != methods for r in rows):
        raise ValueError("Unexpected method or sample")
    expected_types = {"CLOSED": 126, "OPEN": 113} if appendix else {"CLOSED": 416, "OPEN": 645}
    expected_images = 91 if appendix else 96
    if report["phase"] == "full" and (Counter(row["answer_type"] for row in rows) != expected_types
                                      or len({r["image_sha256"] for r in rows}) != expected_images):
        raise ValueError("Unexpected SLAKE cohort")
    if appendix and (report["reference"]["job"] != "505190" or report["cohort"]["reused_control"] != len(outputs)
                     or any(set(r["reference"]) != methods for r in rows)):
        raise ValueError("Appendix control coverage differs")
    if sum(r["reused"] for r in outputs) != report["cohort"]["reused_cast"]:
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
        contrasts = stats["paired_contrasts"] if appendix else stats["baseline_minus_cast"]
        for method, estimate in contrasts.items():
            reference = [row["reference"][method] if appendix else row["scores"]["CAST"] for row in cohort]
            if appendix and abs(100 * sum(reference) / len(reference) - stats["reference_scores"][method]) > 1e-10:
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
