#!/usr/bin/env python3
"""Train and independently verify a selected part of the registered 42-condition study."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import torch

import original_evidence as evidence
from portable_lock import exclusive, locked
from dropout_project.data import _ensure_archive

ROOT = Path(__file__).resolve().parents[1]
SCOPES = {"a": {"a"}, "b": {"b"}, "main": {"a", "b"},
          "extension": {"extension"}, "all": {"a", "b", "extension"}}


def order(config):
    # Run the key 2048-wide controls first, then the small-p diagnostic.
    keys = [("a",1.), ("a",.5), ("a",.1), ("b",.5), ("b",.1),
            ("a",.3), ("a",.7), ("b",1.), ("b",.3), ("b",.7), ("extension",.5)]
    return (keys.index((config["panel"],config["keep_probability"])), config["seed"], config["placement"])


def queue_for(scope):
    return sorted((c for c in evidence.logical_conditions() if c["panel"] in SCOPES[scope]), key=order)


def bind_runtime(directory, identity):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = directory/"matrix-runtime.json"
    if stamp.exists():
        if evidence.readj(stamp) != identity:
            raise ValueError(f"Existing work belongs to another training implementation, hardware or backend: {directory}")
    elif any(p.name not in {"matrix.lock", ".locks"} for p in directory.iterdir()):
        raise ValueError(f"Select a fresh output directory for the GPU handoff: {directory}")
    else:
        evidence.engine.atomic_json(stamp, identity)


def start_condition(cfg, args, logs):
    rid = cfg["run_id"]
    dest = args.runs/rid
    # Preserve interrupted partial writes before the first durable checkpoint.
    if dest.exists() and not (dest/"checkpoint.pt").exists():
        attempts = args.runs.parent/"interrupted-attempts"
        attempts.mkdir(exist_ok=True)
        dest.rename(attempts/f"{rid}-{time.time_ns()}")
    cmd = [sys.executable, "-u", str(ROOT/"scripts/run_original.py"), "--panel", cfg["panel"],
           "--keep", str(cfg["keep_probability"]), "--placement", cfg["placement"],
           "--seed", str(cfg["seed"]), "--output", str(args.runs), "--data-dir", str(args.data_dir),
           "--device", args.backend]
    if dest.exists():
        cmd.append("--resume")
    with (logs/(rid+".log")).open("a", encoding="utf8") as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(f"Started {rid}, widths {cfg['hidden_widths']}. Log: {logs/(rid+'.log')}", flush=True)
    return child


def supervise(queue, args, logs):
    jobs, failed = {}, set()
    try:
        while True:
            for rid, child in list(jobs.items()):
                code = child.poll()
                if code is not None:
                    del jobs[rid]
                    if code:
                        failed.add(rid)
                        print(f"Stopped {rid} (exit {code}). See {logs/(rid+'.log')}", flush=True)
            # Verify only after a child exits so a second GPU model never overlaps that worker.
            evidence.publish(args.evidence, args.runs, None, args.data_dir, verify_new=not jobs, backend=args.backend)
            outstanding = [c for c in queue if not evidence.confirmed(args.evidence/"records"/c["run_id"])]
            if not outstanding:
                print(f"Verified {len(queue)}/{len(queue)} requested conditions ({args.scope}).", flush=True)
                return
            active = set(jobs)
            active.update(c["run_id"] for c in outstanding if locked(args.runs/".locks"/(c["run_id"]+".lock")))
            for cfg in outstanding:
                if len(active) >= args.workers:
                    break
                rid = cfg["run_id"]
                dest = args.runs/rid
                if (dest/"failed.json").exists():
                    failed.add(rid)
                if rid in active or rid in failed or (dest/"results.json").exists():
                    continue
                jobs[rid] = start_condition(cfg, args, logs)
                active.add(rid)
            if not active and all(c["run_id"] in failed for c in outstanding):
                raise SystemExit("Remaining conditions failed. Preserve their logs and checkpoints for diagnosis.")
            time.sleep(args.poll)
    finally:
        for child in jobs.values():
            if child.poll() is None:
                child.terminate()
        for child in jobs.values():
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT/"runs")
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data")
    parser.add_argument("--evidence", type=Path, default=ROOT/"evidence")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--scope", choices=list(SCOPES), default="a")
    parser.add_argument("--plan", action="store_true", help="List the exact requested conditions and exit without running.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--poll", type=int, default=15)
    args = parser.parse_args()
    if args.workers < 1 or args.poll < 2:
        parser.error("Choose at least one worker and at least two seconds between polls.")
    queue = queue_for(args.scope)
    if args.plan:
        for cfg in queue:
            print(cfg["run_id"], cfg["hidden_widths"])
        print(f"{len(queue)} registered conditions in scope {args.scope}.")
        return
    if args.backend == "cuda" and args.workers != 1:
        parser.error("This single-GPU launcher runs one training process at a time.")
    if torch.__version__.split("+")[0] != "2.8.0":
        parser.error(f"Install torch 2.8.0 for this frozen experiment (found {torch.__version__}).")
    device = torch.device(args.backend)
    evidence.engine.configure_runtime(device, 4)
    identity = evidence.engine.runtime(device, 4)
    identity["protocol_sha256"] = evidence.engine.digest(evidence.FROZEN)
    if args.runs.resolve() == args.evidence.resolve():
        parser.error("Use separate paths for --runs and --evidence.")
    with exclusive(args.runs/"matrix.lock"):
        bind_runtime(args.runs, identity)
        bind_runtime(args.evidence, identity)
        _ensure_archive(args.data_dir, args.download)
        logs = args.runs.parent/"logs"
        logs.mkdir(parents=True, exist_ok=True)
        print(f"{args.scope}: {len(queue)} conditions, backend={args.backend}, logs={logs}", flush=True)
        supervise(queue, args, logs)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Run the same command to continue from the last checkpoint.", flush=True)
        sys.exit(130)
