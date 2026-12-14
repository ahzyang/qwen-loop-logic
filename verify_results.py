"""Read-only CPU checks for the published Chinese logic experiments (Python 3.10+)."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parent / "QwenLogic"
LAB = PROJECT / "LoopLab"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def verify_looplab():
    report = json.loads((LAB / "summary.json").read_text("utf-8"))
    followup = json.loads((LAB / "posthoc.json").read_text("utf-8"))["third"]
    seeds = report["seeds"]
    index = defaultdict(list)
    for row in read_csv(LAB / "data" / "eval_index.csv"):
        index[row["split"]].append((row["id"], row["gold"]))
    results = defaultdict(list)
    for row in read_csv(LAB / "predictions.csv"):
        results[row["split"], int(row["seed"])].append(row)
    require(set(index) == set(report["datasets"]), "Unexpected evaluation splits")
    require(set(results) == {(s, t) for s in index for t in seeds}, "Missing or extra split/seed")
    print("split        n     one      d1      d2      d3      d4    pc_1    pc_4")
    for split, expected in index.items():
        data = report["datasets"][split]
        require(len(expected) == data["n"] == len({i for i, _ in expected}), f"Bad IDs: {split}")
        runs = [results[split, seed] for seed in seeds]
        for seed, rows in zip(seeds, runs):
            require([(r["id"], r["gold"]) for r in rows] == expected, f"Bad order: {split}/{seed}")
        scores = {}
        for name, record in data["metrics"].items():
            if split == "dev" and name in ("untrained", "undamped"):
                continue  # These ablations only exist in the raw arrays.
            counts = []
            for rows in runs:
                require(all(r[name] in {"A", "B", "C", "D"} for r in rows), f"Invalid {split}/{name}")
                counts.append(sum(r[name] == r["gold"] for r in rows))
            pct = 100 * sum(counts) / (len(seeds) * data["n"])
            require(counts == record["counts"] and abs(pct-record["pct"]) < 0.000051,
                    f"Accuracy mismatch: {split}/{name}")
            scores[name] = pct
        columns = ["one", "d1", "d2", "d3", "d4", "pc_1", "pc_4"]
        print(f"{split:<9} {data['n']:4d}" + "".join(f"{scores[m]:8.2f}" for m in columns))
        if split in followup:
            for ref, field in (("one", "vs_matched"), ("d1", "vs_same")):
                comparison = followup[split][field]
                for j, rows in enumerate(runs):
                    fixed = sum(r["d3"] == r["gold"] != r[ref] for r in rows)
                    spoiled = sum(r["d3"] != r["gold"] == r[ref] for r in rows)
                    require((fixed, spoiled) == (comparison["fixed"][j], comparison["spoiled"][j]),
                            f"Paired counts mismatch: {split}/{ref}/{seeds[j]}")
                require(abs(scores["d3"] - scores[ref] - comparison["pp"]) < 0.000051,
                        f"Paired change mismatch: {split}/{ref}")
    record = followup["test"]["vs_matched"]
    net = [a-b for a, b in zip(record["fixed"], record["spoiled"])]
    print(f"test / d3 vs one: {record['pp']:+.4f} pp, net correct per seed: {net}")
    print("Verified", sum(map(len, results.values())), "LoopLab prediction rows.", flush=True)


def verify_joint():
    root = PROJECT / "JointStudy"
    data = json.loads((root / "summary.json").read_text("utf-8"))
    seeds = data["seeds"]
    index = defaultdict(list)
    for row in read_csv(LAB / "data" / "eval_index.csv"):
        index[row["split"]].append((row["id"], row["gold"]))
    expected_ids = json.loads((root / "reserve_index.json").read_text("utf-8"))["ids"]
    results = defaultdict(list)
    for r in read_csv(root / "predictions.csv"):
        results[r["split"], int(r["seed"])].append(r)
    require(seeds == [42, 43, 44], "Unexpected JointStudy seeds")
    index["reserve"] = [(r["id"], r["gold"]) for r in results["reserve", seeds[0]]]
    require([i for i, _ in index["reserve"]] == expected_ids, "Reserve ID mismatch")
    require(set(index) == set(data["datasets"]), "Unexpected JointStudy splits")
    require(set(results) == {(s, t) for s in index for t in seeds}, "Missing split or seed")
    columns = ["q25", "one", "damp3", "joint1", "joint3"]
    print("\nJointStudy\nsplit        n     q25     one   damp3  joint1  joint3")
    for split, expected in index.items():
        runs = [results[split, seed] for seed in seeds]
        part = data["datasets"][split]
        require(len(expected) == part["n"] == len(set(i for i, _ in expected)), "Bad row count")
        for rows in runs:
            require([(r["id"], r["gold"]) for r in rows] == expected, f"ID mismatch: {split}")
            require(all(r["gold"] in list("ABCD") for r in rows), "Invalid label")
        scores = {}
        for key, record in part["metrics"].items():
            if key not in columns:
                require(all(len({r[key] for r in triplet}) == 1 for triplet in zip(*runs)),
                        f"Reference prediction changed: {key}")
            selected = runs if key in columns else runs[:1]
            counts = [sum(r[key] == r["gold"] for r in rows) for rows in selected]
            require(all(r[key] in list("ABCD") for rows in selected for r in rows), "Invalid choice")
            pct = 100 * sum(counts) / (len(selected) * part["n"])
            require(counts == record["counts"] and abs(pct-record["pct"]) < 0.000051,
                    f"Accuracy mismatch: {split}/{key}")
            scores[key] = pct
        for tag, comparison in part["paired"].items():
            a, b = tag.split("-")
            require(abs(scores[a]-scores[b]-comparison["pp"]) < 0.000051, f"Bad difference: {tag}")
            for j, rows in enumerate(runs if a in columns or b in columns else runs[:1]):
                fixed = sum(r[a] == r["gold"] != r[b] for r in rows)
                spoiled = sum(r[b] == r["gold"] != r[a] for r in rows)
                require([fixed, spoiled, fixed-spoiled] ==
                        [comparison[k][j] for k in ("fixed", "spoiled", "net")], f"Bad counts: {tag}")
        print(f"{split:<9} {part['n']:4d}" + "".join(f"{scores[m]:8.2f}" for m in columns))
    print("Verified", sum(map(len, results.values())), "JointStudy prediction rows.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also check all stages and NPZ scores with NumPy")
    args = parser.parse_args()
    verify_looplab()
    verify_joint()
    if args.full:
        if not __debug__ or sys.flags.optimize:
            parser.error("Use Python without -O for the archived assertion checks")
        try:
            import numpy  # noqa: F401
        except ImportError:
            parser.error("Install NumPy with python -m pip install -r requirements.txt")
        for script, flags in (
            ("verify.py", []),
            ("DepthStudy/check_outputs.py", []),
            ("RecurStudy/check.py", ["--logits", "--sha"]),
            ("LoopLab/verify.py", ["--sha"]),
            ("JointStudy/report.py", []),
        ):
            path = PROJECT / script
            print(f"\n[{script}]", flush=True)
            subprocess.run([sys.executable, "-B", "-X", "utf8", path.name, *flags],
                           cwd=path.parent, check=True)
        print("All five stages verified on CPU.")


if __name__ == "__main__":
    main()
