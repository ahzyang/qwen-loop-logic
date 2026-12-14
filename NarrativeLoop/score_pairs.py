"""Evaluate independent FANToM accessibility predictions, grouped by context and actor."""
import argparse
from collections import defaultdict
from itertools import chain
from statistics import mean
import json
import re
import tarfile
from pathlib import Path
from audit import read_input, fan_audit, csv_rows


def truth_and_rules(source):
    with tarfile.open(source, "r:gz") as f:
        rows = json.load(f.extractfile("fantom_v1.json"))
    truth, fewest = {}, {}
    for r in rows:
        seq = [x.split(":", 1)[0].strip() for x in r["short_context"].strip().splitlines() if ":" in x]
        least = min(dict.fromkeys(seq), key=seq.count)
        for i, q in enumerate(r["infoAccessibilityQAs_binary"]):
            if q["correct_answer"] == "no:long":
                continue
            key = (r["set_id"], i)
            actor = re.fullmatch(r"Does (.+?) know this information\?", q["question"])[1]
            truth[key] = q["correct_answer"]
            fewest[key] = "no" if actor == least else "yes"
    return truth, fewest


def score(index, truth, predictions):
    if predictions.keys() != truth.keys():
        raise ValueError(f"Missing {len(truth.keys()-predictions.keys())} or unexpected "
                         f"{len(predictions.keys()-truth.keys())} keys. Use all short binary questions.")
    if set(predictions.values()) - {"yes", "no"}:
        raise ValueError("Expected yes or no for each prediction")
    results = defaultdict(list)
    used = set()
    for gid, _, s1, i1, s2, i2 in index:
        a, b = (s1, i1), (s2, i2)
        assert truth[a] != truth[b]
        used.update([a,b])
        results[gid].append(int(predictions[a] == truth[a] and predictions[b] == truth[b]))
    return {"short_binary_accuracy": mean(int(predictions[k] == v) for k,v in truth.items()),
            "n_groups": len(results), "n_queries_in_pairs": len(used),
            "both_correct_group_macro": mean(mean(v) for v in results.values()),
            "both_correct_pair_micro": mean(chain.from_iterable(results.values()))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--predictions", type=Path)
    args = p.parse_args()
    source = read_input(args.cache, "fantom.tar.gz", False)
    _, index = fan_audit(source)
    truth, fewest = truth_and_rules(source)
    if args.predictions:
        pred = {}
        for r in csv_rows(args.predictions):
            key = (r["set_id"], int(r["qa_index"]))
            if key in pred:
                raise ValueError(f"Duplicate key {key}")
            pred[key] = r["prediction"].strip().lower()
        out = score(index, truth, pred)
    else:
        out = {"fewest_lines": score(index, truth, fewest),
               "everyone_knows": score(index, truth, dict.fromkeys(truth, "yes"))}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
