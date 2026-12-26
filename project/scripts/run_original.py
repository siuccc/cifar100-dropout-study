#!/usr/bin/env python3
"""Run one registered condition on the official CIFAR-100 split, with durable checkpoints."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import presentation_experiment as engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["a", "b", "extension"], required=True)
    parser.add_argument("--keep", type=float, required=True)
    parser.add_argument("--placement", choices=["none", "all", "first", "last"], default="all")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    common = json.loads((ROOT / "configs/original-width.json").read_text())
    if common["panel_a_widths"] != [2048]*3 or common["panel_b_expected_widths"] != [256,256,512] or common["extension_widths"] != [512]*3:
        parser.error("unexpected registered architecture")
    if args.threads < 1:
        parser.error("threads must be positive")
    device = torch.device(args.device)
    engine.configure_runtime(device, args.threads)
    cfg = engine.condition(common, args.panel, args.keep, args.placement, args.seed, "formal")
    print(f"Preparing official data for {cfg['run_id']} {cfg['hidden_widths']} params={cfg['parameter_count']}", flush=True)
    data = engine.prepare(common, args.data_dir, device, args.download)
    engine.run_one(cfg, data, args.output, device, args.threads, resume=args.resume, data_dir=args.data_dir, checkpoint_every=10)


if __name__ == "__main__":
    main()
