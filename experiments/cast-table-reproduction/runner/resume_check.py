"""Exercise the r1 import and r2 reduced submission with synthetic Slurm receipts."""
from contextlib import redirect_stdout
import errno
import fcntl
from io import StringIO
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from decoders import SETTINGS
import experiment as exp
import submit
from verify_download import check


def evidence(method):
    match method:
        case "VCD" | "DoLA":
            return dict(steps=1, fa2_layer0_calls=1, contrast_steps=1, filtered_steps=1,
                        cache_dtype="torch.bfloat16", noise_rms=0.1, selected_layers={"16": 1})
        case "OPERA":
            return dict(probes=5, steps=1, retrospection_checks=1, penalty_steps=1,
                        attention_dtype="torch.bfloat16", cache_policy="shared_prefix_suffix_only",
                        prefix_cache_rows=1, probe_retained_layers=0, prefix_cache_bytes=100,
                        cuda_peak_reserved_bytes=1010, cuda_peak_allocated_bytes=1000)
        case "ARCD":
            return dict(embedding_calls=1, attention_calls=32, cfg_steps=1, roi_tokens=1,
                        embedding_delta=0.1, attention_bias=1.0, contrast_steps=1)
        case "CAST":
            return dict(rope_factors=["short"], fa2_calls=64, attention_reference={"0": {}}, roi_tokens=1)


def case_file(logs, job, method, sid, identity):
    path = logs / job / "cases" / method / (sid + ".json")
    exp.write(path, dict(plan=identity, method=method, sample_id=sid, ids=[32000], prediction="test",
                         evidence=evidence(method), input_sha256=exp.digest(sid),
                         environment=dict(backend=SETTINGS[method]["backend"],
                                          dtype="torch.bfloat16", model_source_sha256="phi")))
    return path


def run(r1_source):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        r1, r2, logs = root / "slake-decoding-r1", root / "slake-decoding-r2", root / "logs"
        prior, state = r1 / "state", r2 / "state"
        prior.mkdir(parents=True)
        r2.mkdir()
        old_lock = prior / "submit.lock"
        old_lock.write_text("original lock\n")
        native_flock = fcntl.flock

        def nfs_flock(file, operation):
            flags = fcntl.fcntl(file.fileno(), fcntl.F_GETFL)
            if operation & fcntl.LOCK_EX and (flags & os.O_ACCMODE) == os.O_RDONLY:
                raise OSError(errno.EBADF, "Exclusive lock needs a writable descriptor on NFS")
            return native_flock(file, operation)
        ids = [f"slake-en-test-{i:04d}" for i in range(8)]
        input_plan = {"sha256":"spatial", "cases":{
            sid: {"case":{"answer_type":"OPEN" if i % 2 else "CLOSED", "image_sha256":f"image-{i//2}"}}
            for i, sid in enumerate(ids)}}
        label_path = root / exp.cast_full.LABELS
        exp.write(label_path, {sid:{"answer":"test"} for sid in ids})
        files = {p: h for h, p in (row.split(maxsplit=1) for row in
                                   (r1_source / "SHA256SUMS").read_text().splitlines())}
        for rel in ["decoders.py", "opera.py", "experiment.py", "submit.py", "SHA256SUMS"]:
            shutil.copyfile(r1_source / rel, r1 / rel)
        frozen = dict(spatial_plan="spatial", case_ids=ids, pilot_ids=ids, labels=exp.sha(label_path),
                      methods=SETTINGS, reuse={"outputs":{}}, eos=32000, cap=256, fixture="fixture",
                      parent=exp.PARENT, checkpoints={})
        old = {**frozen, "sources":{"spatial":{}, "comparison":{n:files[n] for n in
                                                              ("decoders.py", "opera.py", "experiment.py", "submit.py")}}}
        old["sha256"] = exp.digest(old)
        exp.write(prior / "plan.json", old)
        new = {**old, "sha256":"new-plan", "sources":{"spatial":{}, "comparison":{"decoders.py":files["decoders.py"]}}}
        job = submit.R1_PILOT
        ticket = dict(job=job, phase="pilot", plan=old["sha256"],
                      assignments=[[(m, sid) for m in exp.METHODS for sid in ids]])
        exp.write(prior / "jobs" / "pilot" / (job + ".json"), ticket)
        exp.write(logs / job / "submission.json", ticket)
        exp.write(logs / job / "workers" / "0.json", dict(failed=1))
        for method in ("VCD", "DoLA"):
            for sid in ids:
                path = case_file(logs, job, method, sid, old["sha256"])
                exp.write(prior / "completed" / method / (sid + ".json"),
                          dict(job=job, plan=old["sha256"], sha256=exp.sha(path)))

        def accounting(job):
            return {f"{job}_0": ["FAILED", "1:0"] if job == submit.R1_PILOT else ["COMPLETED", "0:0"]}, "mock"

        transcript = StringIO()
        with (patch.multiple(exp, STATE=state, LOGS=logs, old_plan=lambda: input_plan,
                             validate_input=lambda row: (None, row["case"]["sid"])),
              patch.object(fcntl, "flock", nfs_flock),
              patch.object(exp.cast_full, "FIXTURE", root),
              patch.object(exp.cast_run, "inputs", lambda: {"model_attention_source_sha256": "phi"}),
              patch.multiple(submit, HERE=r2, STATE=state, LOGS=logs, live=lambda j:[], archive_job=accounting),
              patch.object(submit.resource, "ariel_options", lambda with_slots: ([], 1)),
              patch.object(submit.resource, "discover_python", lambda: "/test/python"),
              patch.object(submit.resource, "checked", lambda *a: ""),
              patch.object(submit.resource, "command",
                           lambda *a: SimpleNamespace(returncode=0, stdout="888888", stderr="")),
              redirect_stdout(transcript)):
            for sid, row in input_plan["cases"].items():
                row["case"]["sid"] = sid
            submit.import_r1_pilot(new)
            submit.import_r1_pilot(new)
            assert submit.pending(new, "pilot") == [(m, sid) for m in ("OPERA", "ARCD", "CAST") for sid in ids]
            submit.submit(new, "pilot")
            t = exp.read(state / "jobs" / "pilot" / "888888.json")
            assert sum(map(len, t["assignments"])) == 24
            for method, sid in t["assignments"][0]:
                path = case_file(logs, "888888", method, sid, new["sha256"])
                exp.immutable(exp.record_path(method, sid),
                              dict(job="888888", plan=new["sha256"], sha256=exp.sha(path)))
            submit.verify(new, "pilot")
            report = exp.read(logs / "888888" / "report.json")
            assert report["cohort"]["complete"] == 40 and report["cohort"]["historical_failed_workers"] == 1
            assert report["prior_pilot_reuse"]["counts"] == {"VCD": 8, "DoLA": 8}
            submit.pack("888888")
            check(logs / "888888" / "slake-decoding-888888.tar.gz")
            file = logs / job / "cases" / "VCD" / (ids[0] + ".json")
            file.write_text(file.read_text() + " ")
            try:
                exp.output(new, "VCD", ids[0])
            except RuntimeError as error:
                assert "integrity failed" in str(error)
            else:
                raise AssertionError("Edited original artifact passed hash verification")
        assert old_lock.read_text() == "original lock\n"
        assert "SLAKE_R1_IMPORTED 505167 VCD=8 DoLA=8" in transcript.getvalue()
        assert "pending 24" in transcript.getvalue()
        assert "LOCAL_VERIFIED pilot" in transcript.getvalue()
    print("PILOT_RESUME_CHECK_PASS: NFS lock mode, 16 prior outputs retained, 24 submitted, 40 verified, tampering rejected")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
