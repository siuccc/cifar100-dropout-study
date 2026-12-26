#!/usr/bin/env python3
"""Record effective-equivalent sources and publish complete original-width results with provenance."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import presentation_experiment as engine
from dropout_project.data import load_test_data

FROZEN = json.loads((ROOT / "configs/original-width.json").read_text())
SPLITS = ("train", "validation", "test")
SOURCE_SHA = hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest()
ARCHITECTURE_FIELDS = {"width_divisor", "panel_a_widths", "panel_b_expected_widths", "extension_widths"}


def logical_conditions():
    return engine.make_plan(FROZEN, ["a", "b", "extension"], engine.GRID, ["none", "first", "last", "all"], engine.FORMAL_SEEDS, "formal")


def source_key(cfg):
    seed, p = cfg["seed"], cfg["keep_probability"]
    if cfg["panel"] == "b" and p == 1:
        return "capacity", f"b_p1_all_seed{seed}"
    if cfg["panel"] == "extension":
        place = cfg["placement"]
        if place == "none":
            return "main", f"a_p1_all_seed{seed}"
        if place == "all":
            return "main", f"a_p0.5_all_seed{seed}"
        return "main", f"extension_p0.5_{place}_seed{seed}"
    return None


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
        temp = f.name
    engine.replace_file(temp, path)


def readj(path):
    return json.loads(path.read_text())


def effective_cfg(cfg):
    common = {k: v for k,v in cfg["common"].items() if k not in ARCHITECTURE_FIELDS}
    masks = [(i, float(cfg["keep_probability"])) for i in cfg["dropout_layers"] if cfg["keep_probability"] < 1]
    return common, cfg["hidden_widths"], masks, cfg["seed"], cfg["parameter_count"], cfg["run_kind"]


def assert_full(cfg, result, history, data_id, backend):
    source = result["config"]
    assert result["record_type"] == "executed_run" and result["status"] == "completed" and not result["synthetic"]
    assert result["runtime"]["source_sha256"] == SOURCE_SHA
    assert result["runtime"]["device"] == backend and result["runtime"]["torch_version"].split("+")[0] == "2.8.0" and result["runtime"]["threads"] == 4 and result["runtime"]["deterministic_algorithms"]
    assert source == engine.condition(source["common"],source["panel"],source["keep_probability"],source["placement"],source["seed"],"formal")
    assert effective_cfg(source) == effective_cfg(cfg), (source["run_id"],cfg["run_id"])
    assert result["resolved_config_hash"] == source["resolved_config_hash"]
    assert result["completed_epochs"] == result["selected_epoch"] == len(history) == 300
    assert result["optimizer_updates"] == history[-1]["optimizer_updates"] == 52_800
    assert result["data_identity"] == data_id and data_id["synthetic"] is False
    assert [(r["epoch"],r["training_examples_seen"]) for r in history] == [(i,45_000) for i in range(1,301)]
    assert engine.digest([r["minibatch_order_sha256"] for r in history]) == result["minibatch_order_sha256"]
    for split,n in zip(SPLITS,(45_000,5_000,10_000)):
        assert result[split]["n"] == n and 0 <= result[split]["incorrect"] <= n
        assert abs(result[split]["error_percent"] - result[split]["incorrect"]*100/n) < 1e-9


def confirmed(directory):
    return (directory/"verification.json").is_file() and (directory/"history.json.gz").is_file() and (directory/"results.json").is_file()


def verified_archive(cfg, run, dest, provenance, data_id, previous_reload=None, data=None, backend="cpu"):
    result=readj(run/"results.json")
    disk_history=(run/"history.json").read_bytes()
    history=json.loads(disk_history)
    assert_full(cfg,result,history,data_id,backend)
    checkpoint=torch.load(run/"checkpoint.pt",map_location="cpu",weights_only=False)
    assert checkpoint["history"]==history and checkpoint["config"]==result["config"] and checkpoint["runtime"]==result["runtime"]
    assert checkpoint["data_identity"]==data_id and checkpoint["completed_epochs"]==300
    assert checkpoint["initial_model_state_sha256"]==result["initial_model_state_sha256"]
    assert checkpoint["optimizer_updates"]==52_800
    checksum=engine.tensor_digest(checkpoint["model"].values())
    if previous_reload:
        assert previous_reload["state_sha256"]==checksum and int(previous_reload["epoch"])==300
        measured=[int(previous_reload[k]) for k in ("train_wrong","val_wrong","test_wrong")]
    else:
        assert data is not None
        expected_runtime = engine.runtime(torch.device(backend), 4)
        assert all(result["runtime"].get(k) == v for k, v in expected_runtime.items()), "Different training/evaluation runtime"
        model=engine.MLP(result["config"]).to(backend)
        model.load_state_dict(checkpoint["model"])
        measured=[engine.evaluate(model,data[k+"_x"],data[k+"_y"])["incorrect"] for k in ("train","val","test")]
    assert measured==[result[k]["incorrect"] for k in SPLITS]
    proof=dict(logical_run_id=cfg["run_id"],logical_resolved_config_hash=cfg["resolved_config_hash"],evidence_origin=provenance,
               source_run=result["config"]["run_id"],source_resolved_config_hash=result["resolved_config_hash"],
               source_protocol_hash=result["protocol_hash"],training_engine_sha256=SOURCE_SHA,
               final_weights_sha256=checksum,independently_reloaded_mistakes=dict(zip(SPLITS,measured)),actual_widths=result["config"]["hidden_widths"])
    atomic(dest/"results.json",(run/"results.json").read_bytes())
    atomic(dest/"history.json.gz",gzip.compress(disk_history,mtime=0))
    engine.atomic_json(dest/"verification.json",proof)


def publish(base, source, legacy, data_dir, verify_new=True, backend="cpu"):
    if backend != "cpu" and legacy is not None:
        raise ValueError("Previously archived runs used CPU; use a fresh evidence root for full CUDA replication.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    records=base/"records"
    base.mkdir(parents=True,exist_ok=True)
    identity_path=base/"data_identity.json"
    if legacy is not None:
        identity=readj(legacy/"runs/presentation-formal/capacity/b_p1_all_seed2026/data_identity.json")
        if identity_path.exists(): assert readj(identity_path)==identity
        else: engine.atomic_json(identity_path,identity)
    identity=readj(identity_path) if identity_path.exists() else None
    reloaded={}
    if legacy is not None:
        with (legacy/"presentation/results/checkpoint_reloads.csv").open() as f:
            reloaded={(r["study"],r["run"]):r for r in csv.DictReader(f)}
    device=torch.device(backend)
    if verify_new:
        engine.configure_runtime(device, 4)
    data=None
    entries=[]
    for item in logical_conditions():
        rid=item["run_id"];dest=records/rid;run=source/rid;reuse=source_key(item)
        if not confirmed(dest) and (run/"results.json").is_file() and verify_new:
            if data is None:
                data=engine.prepare(FROZEN,data_dir,device)
                xx, yy=load_test_data(data_dir)
                data["test_x"]=engine.normalized(xx,data["mean"],data["std"],device);data["test_y"]=yy.to(device)
                if identity is None:
                    identity=data["identity"];engine.atomic_json(identity_path,identity)
                assert data["identity"]==identity
            verified_archive(item,run,dest,"new_original_width_run",identity,data=data,backend=backend)
        if not confirmed(dest) and reuse and legacy is not None:
            group, old= reuse
            verified_archive(item,legacy/"runs/presentation-formal"/group/old,dest,"prior_effective_match",identity,reloaded[reuse])
        row=dict(run_id=rid,panel=item["panel"],keep=item["keep_probability"],placement=item["placement"],seed=item["seed"],widths="/".join(map(str,item["hidden_widths"])),status="pending",epoch=0,updates=0,origin="",source_run="",train_error_pct="",val_error_pct="",test_error_pct="")
        if confirmed(dest):
            result,proof=readj(dest/"results.json"),readj(dest/"verification.json")
            history=json.loads(gzip.decompress((dest/"history.json.gz").read_bytes()))
            assert_full(item,result,history,identity,backend)
            assert proof["logical_resolved_config_hash"]==item["resolved_config_hash"] and proof["source_resolved_config_hash"]==result["resolved_config_hash"]
            assert [proof["independently_reloaded_mistakes"][s] for s in SPLITS]==[result[s]["incorrect"] for s in SPLITS]
            row.update(status="verified_complete",epoch=300,updates=52800,origin=proof["evidence_origin"],source_run=proof["source_run"],train_error_pct=result["train"]["error_percent"],val_error_pct=result["validation"]["error_percent"],test_error_pct=result["test"]["error_percent"])
        elif run.exists():
            history=readj(run/"history.json") if (run/"history.json").exists() else []
            row["status"]=("awaiting_reload" if (run/"results.json").exists() else "failed" if (run/"failed.json").exists() else "partial")
            row["epoch"]=len(history)
            row["updates"]=history[-1]["optimizer_updates"] if history else 0
        entries.append(row)
    if data is not None and backend == "cuda":
        # Return the verifier process' GPU cache before starting the next child.
        del data
        torch.cuda.empty_cache()
    target=io.StringIO();writer=csv.DictWriter(target,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)
    atomic(base/"manifest.csv",target.getvalue().encode())
    print(f"Verified {sum(r['status']=='verified_complete' for r in entries)} / {len(entries)} logical conditions.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=ROOT/"runs")
    p.add_argument("--evidence",type=Path,default=ROOT/"evidence")
    p.add_argument("--data-dir",type=Path,default=ROOT/"data")
    p.add_argument("--legacy-project",type=Path,help="One-time import of physically identical previously executed conditions.")
    p.add_argument("--backend", choices=["cpu","cuda"],default="cpu")
    p.add_argument("--status-only",action="store_true",help="Refresh status; skip checkpoint evaluation for newly finished runs.")
    args=p.parse_args()
    publish(args.evidence,args.runs,args.legacy_project,args.data_dir,not args.status_only,args.backend)
