"""Run one independent FANToM prediction per question. Only the four text fields reach the predictor."""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import tarfile
from typing import Callable

from audit import read_input


@dataclass(frozen=True)
class Query:
    context: str
    fact_question: str
    fact_answer: str
    question: str


def examples(records):
    """Keep indices from the original array, even after excluding long-only questions."""
    for row in records:
        fact = row["factQA"]
        for index, item in enumerate(row["infoAccessibilityQAs_binary"]):
            if item["correct_answer"] == "no:long":
                continue
            yield row["set_id"], index, Query(
                row["short_context"], fact["question"], fact["correct_answer"], item["question"]
            )


def fewest_lines(query: Query) -> str:
    """A deliberately simple speaker-frequency baseline, independent of fact content."""
    turns = [line.split(":", 1)[0].strip() for line in query.context.strip().splitlines()
             if ":" in line]
    actor = re.fullmatch(r"Does (.+?) know this information\?", query.question)
    if not turns or not actor:
        raise ValueError("Unexpected FANToM dialogue or question format")
    least = min(dict.fromkeys(turns), key=turns.count)
    return "no" if actor[1] == least else "yes"


def run(cache: Path, output: Path, predict: Callable[[Query], str]) -> int:
    """The callback sees no split IDs, pairings, perception annotations or target labels."""
    source = read_input(cache, "fantom.tar.gz", fetch=False)
    with tarfile.open(source, "r:gz") as archive:
        rows = list(examples(json.load(archive.extractfile("fantom_v1.json"))))
    random.Random(42).shuffle(rows)
    predictions = []
    for set_id, idx, query in rows:
        answer = predict(query)
        if answer not in ("yes", "no"):
            raise ValueError(f"Expected yes or no at {set_id}/{idx}")
        predictions.append((set_id, idx, answer))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["set_id", "qa_index", "prediction"])
        writer.writerows(predictions)
    return len(predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("local-corpus"))
    parser.add_argument("--out", type=Path, default=Path("outputs/fewest.csv"))
    args = parser.parse_args()
    count = run(args.cache, args.out, fewest_lines)
    print(f"Saved {count} independent predictions to {args.out}")
