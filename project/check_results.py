"""Check the 42 saved GPU records against the experiment plan and both CSV files."""

from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"


def rows(filename):
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    recipe = ROOT / "configs/original-width.json"
    config = json.loads(recipe.read_bytes())
    engine_hash = sha256(
        (ROOT / "scripts/presentation_experiment.py").read_bytes()
    ).hexdigest()
    summary = json.loads((DATA / "summary.json").read_bytes())
    assert sha256(recipe.read_bytes()).hexdigest() == summary["protocol_sha256"]
    identity = json.loads((DATA / "data_identity.json").read_bytes())
    expected = {
        (panel, rate, "all")
        for panel in ("a", "b")
        for rate in config["retention_grid"]
    }
    expected.update(
        ("extension", 0.5, layer) for layer in ("none", "all", "first", "last")
    )
    runs = defaultdict(dict)
    for row in rows("manifest.csv"):
        name = row["run_id"]
        folder = DATA / "records" / name
        result = json.loads((folder / "results.json").read_bytes())
        proof = json.loads((folder / "verification.json").read_bytes())
        with gzip.open(folder / "history.json.gz", "rt", encoding="utf-8") as handle:
            history = json.load(handle)
        assert [obs["epoch"] for obs in history] == list(range(1, 301)), name
        assert (
            result["completed_epochs"]
            == result["selected_epoch"]
            == int(row["epoch"])
            == 300
        ), name
        assert (
            history[-1]["optimizer_updates"]
            == result["optimizer_updates"]
            == int(row["updates"])
            == 52800
        ), name
        assert (
            result["status"] == "completed" and row["status"] == "verified_complete"
        ), name
        assert result["runtime"]["device"] == "cuda" and not result["synthetic"], name
        assert (
            engine_hash
            == result["runtime"]["source_sha256"]
            == proof["training_engine_sha256"]
        ), name
        assert (
            result["config"]["common"] == config and result["data_identity"] == identity
        ), name
        assert proof["logical_run_id"] == name == result["config"]["run_id"], name
        key = (row["panel"], float(row["keep"]), row["placement"])
        assert key == (
            result["panel"],
            result["keep_probability"],
            result["placement"],
        ), name
        widths = [int(n) for n in row["widths"].split("/")]
        assert (
            widths == proof["actual_widths"] == result["config"]["hidden_widths"]
        ), name
        seed = int(row["seed"])
        assert seed == result["seed"] and seed not in runs[key], name
        runs[key][seed] = result
        for split, label, size in (
            ("train", "train", 45000),
            ("validation", "val", 5000),
            ("test", "test", 10000),
        ):
            score = result[split]
            assert (
                score["n"] == size
                and score["incorrect"]
                == proof["independently_reloaded_mistakes"][split]
            ), name
            assert math.isclose(
                float(row[label + "_error_pct"]), 100 * score["incorrect"] / size
            ), name
    assert set(runs) == expected and len(expected) == 14
    table = rows("GPU_300epoch_summary.csv")
    assert len(table) == len(expected)
    for row in table:
        key = (row["panel"], float(row["keep"]), row["placement"])
        expected.remove(key)
        group = runs[key]
        assert (
            sorted(group) == config["formal_seeds"]
            and len(group) == int(row["seeds"]) == 3
        )
        for split, label in (
            ("train", "train"),
            ("validation", "val"),
            ("test", "test"),
        ):
            values = [
                100 * run[split]["incorrect"] / run[split]["n"]
                for run in group.values()
            ]
            for suffix, value in (
                ("_mean_pct", mean(values)),
                ("_sd_pp", stdev(values)),
            ):
                assert math.isclose(value, float(row[label + suffix]), abs_tol=1e-9), (
                    key,
                    label,
                    suffix,
                )
        print(key, "test error %.3f +/- %.3f %%" % (mean(values), stdev(values)))
    for seed in config["formal_seeds"]:
        first = runs["extension", 0.5, "first"][seed]
        last = runs["extension", 0.5, "last"][seed]
        for field in ("initial_model_state_sha256", "minibatch_order_sha256"):
            assert first[field] == last[field], (seed, field)
    print(
        "Verified 42 runs, 14 summaries, 300 epochs per run and all three placement pairs."
    )


if __name__ == "__main__":
    verify()
