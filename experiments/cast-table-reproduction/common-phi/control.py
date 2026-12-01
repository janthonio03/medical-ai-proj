"""Discover the Seraph runtime, submit the pilot and verify the Slurm receipts."""
from __future__ import annotations

import argparse
import fcntl
import getpass
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

from run import ARIEL_REBUILD, HERE, LOGS, checkpoint_paths, digest, inputs, need, read, sha, status, write

RUNS = HERE / "runs"
TICKET = RUNS / "submission.json"
JOB_NAME = "cast-spatial-full"
PARTITION = "batch_ugrad"
ACCOUNT = "ugrad"
QOS = "qos_janthonio03_2026_2"
ALLOWED_NODES = {f"ariel-v{i}" for i in range(6, 13)}


def command(*args):
    return subprocess.run(args, text=True, capture_output=True, timeout=45, check=False)


def checked(*args):
    result = command(*args)
    need(result.returncode == 0, f"{args[0]} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def discover_python():
    path = str(ARIEL_REBUILD / ".envs/cast-phi/bin/python")
    checked(path, "-B", "-c",
            "import cv2, flash_attn, numpy, peft, torch, torchvision, transformers; "
            "assert torch.version.cuda and transformers.__version__ == '4.43.0'")
    return path


def count_gpu_jobs():
    queue = checked("squeue", "--all", "--array", "--noheader", "--user=" + getpass.getuser(), "--format=%i|%j")
    total = 0
    for line in queue.splitlines():
        job, name = (part.strip() for part in line.split("|"))
        need(name != JOB_NAME, "Another Spatial pilot is already present in the queue: " + job)
        details = checked("scontrol", "--oneliner", "show", "job", job)
        counts = []
        for tres in re.findall(r"\b(?:Req|Alloc)TRES=([^\s]+)", details):
            generic = re.search(r"(?:^|,)gres/gpu=(\d+)(?=,|$)", tres)
            typed = re.findall(r"(?:^|,)gres/gpu:[^,=]+=(\d+)", tres)
            counts.append(int(generic[1]) if generic else sum(map(int, typed)))
        need(bool(counts), "GPU reservation cannot be verified for job " + job)
        if max(counts) == 0:
            need(not re.search(r"\bTresPer(?:Job|Node|Socket|Task)=\S*gpu", details, re.IGNORECASE),
                 "GPU reservation cannot be counted from TRES for job " + job)
        total += max(counts)
    return total


def ariel_options(with_slots=False):
    association = checked("sacctmgr", "-nP", "show", "assoc", "where", "user=" + getpass.getuser(),
                          "account=" + ACCOUNT, "format=Account,QOS")
    need(any(row[0] == ACCOUNT and QOS in row[1].split(",")
             for row in (line.split("|") for line in association.splitlines()) if len(row) >= 2),
         "The recorded Ariel account and QoS association could not be confirmed")
    qos = checked("sacctmgr", "-nP", "show", "qos", "where", "name=" + QOS, "format=Name,MaxTRESPU")
    rows = [row for row in (line.split("|") for line in qos.splitlines()) if len(row) >= 2 and row[0] == QOS]
    need(len(rows) == 1, "Could not confirm the Ariel QoS GPU limit")
    limits = [int(value) for value in re.findall(r"(?:^|,)gres/gpu(?::normal)?=(\d+)(?=,|$)", rows[0][1])]
    slots = min([4, *limits]) - count_gpu_jobs()
    need(slots > 0, "No remaining slot under the Ariel GPU limit")
    inventory = checked("sinfo", "-h", "-N", "-p", PARTITION, "-o", "%N|%T|%G")
    nodes, eligible = set(), set()
    for line in inventory.splitlines():
        name, state, gres = (part.strip() for part in line.split("|"))
        nodes.add(name)
        if (name in ALLOWED_NODES and re.search(r"\bgpu:normal:[1-9]", gres)
                and not any(word in state.lower() for word in ("drain", "down", "fail", "maint"))):
            eligible.add(name)
    need(bool(eligible), "No eligible normal-GPU node in ariel-v6 through ariel-v12")
    options = [f"--partition={PARTITION}", f"--account={ACCOUNT}", f"--qos={QOS}"]
    excluded = sorted(nodes - eligible)
    if excluded:
        options.append("--exclude=" + ",".join(excluded))
    print("ARIEL_ELIGIBLE_NODES", *sorted(eligible), flush=True)
    return (options, slots) if with_slots else options


def submit(args):
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if TICKET.is_file():
            prior = read(TICKET)
            if prior.get("job_id"):
                print("SERAPH_SPATIAL_JOB_ID=" + prior["job_id"], flush=True)
                print("Existing submission retained. Use status or download.")
                return
            raise RuntimeError("Previous sbatch response was not recorded. Inspect the Seraph queue before retrying.")

        data = inputs()
        paths = checkpoint_paths(data, args.model, args.adapter)
        need(all(path is not None for path, _ in paths), "Model/LoRA missing in the searched locations")
        python = discover_python()
        LOGS.mkdir(exist_ok=True)
        options = ["--parsable", "--job-name=" + JOB_NAME, "--nodes=1", "--ntasks=1",
                   "--gres=gpu:normal:1", "--cpus-per-task=8", "--mem=32G", "--time=01:00:00",
                   "--chdir=" + str(HERE), "--output=" + str(LOGS / "%j.out"),
                   "--error=" + str(LOGS / "%j.err")]
        options.extend(ariel_options())
        model, adapter = (str(path) for path, _ in paths)
        payload = [*options, str(HERE / "job.sh"), python, model, adapter]
        print("SERAPH_RUNTIME", python, model, adapter, flush=True)
        print(checked("sbatch", "--test-only", *payload), flush=True)
        ticket = {"job_id": None, "argv": ["sbatch", *payload], "dataset_sha256": digest(data)}
        write(TICKET, ticket)
        result = command("sbatch", *payload)
        if result.returncode != 0:
            # A definite scheduler rejection can be retried. A timeout or an
            # unparseable accepted response leaves the pending receipt in place.
            TICKET.unlink()
            raise RuntimeError("sbatch rejected the request: " + result.stderr.strip())
        job = result.stdout.strip().split(";", 1)[0]
        need(re.fullmatch(r"[0-9]+", job), "Unrecognized sbatch response: " + result.stdout.strip())
        ticket["job_id"] = job
        write(TICKET, ticket)
        print("SERAPH_SPATIAL_JOB_ID=" + job, flush=True)
        print("STDOUT", LOGS / f"{job}.out", "STDERR", LOGS / f"{job}.err", flush=True)
        print("RESULTS", LOGS / job, flush=True)


def job_status(action):
    need(TICKET.is_file() and read(TICKET).get("job_id"), "No recorded Spatial pilot job")
    job = read(TICKET)["job_id"]
    need(re.fullmatch(r"[0-9]+", job), "Invalid job ID")
    out = LOGS / job
    queued = command("squeue", "--noheader", "--jobs=" + job, "--format=%i|%T|%M|%R")
    acct = command("sacct", "-n", "-P", "--jobs=" + job, "--format=JobIDRaw,State,ExitCode,Elapsed")
    for label, result in (("QUEUE", queued), ("ACCOUNTING", acct)):
        print(label if result.returncode == 0 else label + "_UNAVAILABLE",
              result.stdout.strip() or result.stderr.strip() or "pending")
    logs = [LOGS / f"{job}.{suffix}" for suffix in ("out", "err")]
    for log in logs:
        print("LOG", log)
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4096))
                for line in stream.read().decode(errors="replace").splitlines()[-8:]:
                    print(line)
    status(out, verify=action != "status")
    if action == "status":
        return
    need(acct.returncode == 0 and any(line.split("|")[:3] == [job, "COMPLETED", "0:0"]
                                     for line in acct.stdout.splitlines()),
         "GPU receipts passed; Slurm COMPLETED/0:0 is not yet verified")
    print("SERAPH_SLURM_VERIFIED", job, flush=True)
    if action == "verify":
        print((out / "report.json").read_text(), end="")
        return
    accounting = out / "slurm-accounting.txt"
    archive = out / "CAST_Spatial_Seraph_Results.tar.gz"
    checksum = archive.with_name(archive.name + ".sha256")
    with (out / "pack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not archive.is_file() or not checksum.is_file():
            accounting.write_text(acct.stdout)
            report = read(out / "report.json")
            files = [out / name for name in sorted(report["files"])]
            files.extend([out / "report.json", out / "progress.json", accounting, TICKET, *logs])
            temp = archive.with_name(archive.name + ".part")
            with tarfile.open(temp, "w:gz") as tar:
                for file in files:
                    if file.is_file():
                        tar.add(file, arcname=f"{job}/{file.name}")
            temp.replace(archive)
            checksum_temp = checksum.with_name(checksum.name + ".part")
            checksum_temp.write_text(f"{sha(archive)}  {archive.name}\n")
            checksum_temp.replace(checksum)
        need(checksum.read_text().split()[0] == sha(archive), "Result archive SHA-256 differs")
    print("SERAPH_RESULT_ARCHIVE", archive, flush=True)


def inspect():
    for argv in (("hostname",), ("sinfo", "-h", "-o", "%P|%a|%l|%G"),
                 ("sacctmgr", "-nP", "show", "assoc", "where", "user=" + getpass.getuser(),
                  "format=Account,Partition,QOS"),
                 ("squeue", "--all", "--array", "--noheader", "--user=" + getpass.getuser())):
        if shutil.which(argv[0]):
            result = command(*argv)
            print(argv[0], result.stdout.strip() or result.stderr.strip() or "empty")
    try:
        print("SERAPH_PYTHON", discover_python())
    except RuntimeError as error:
        print(error)
    for path, assets in checkpoint_paths(inputs(), None, None):
        print("SERAPH_ASSET", path, "checkpoint files", len(assets))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("submit", "status", "verify", "download", "inspect"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.action == "submit":
        submit(args)
    elif args.action == "inspect":
        inspect()
    else:
        job_status(args.action)


if __name__ == "__main__":
    main()
