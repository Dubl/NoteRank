"""Recompute the R 0028 similarity lead from an authorized supplement replay."""
import argparse
import csv
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def evaluate(folder):
    case, = (row for row in rows(folder / "historical/historical-ranks.csv")
             if (row["model"], row["query"], row["id"]) == ("primary", "all", "right"))
    cutoff = float(case["similarity"]) - float(case["highest_IAM"])
    if not 0 < cutoff <= 2:
        raise ValueError("Invalid similarity lead")
    results = folder / "results"
    columns = {f"R{i:03d}" for i in range(1, 658)}
    queries, writers = set(), set()
    correct = passing = hits = absent = 0
    for row, truth in zip(rows(results / "primary.csv"), rows(results / "truth.csv"), strict=True):
        q = row.pop("query_id")
        writer = truth["reference_id"]
        if q != truth["query_id"] or q in queries or writer in writers or set(row) != columns:
            raise ValueError("Unexpected matrix or truth mapping")
        queries.add(q)
        writers.add(writer)
        scores = {key: float(value) for key, value in row.items()}
        if not all(-1 <= score <= 1 for score in scores.values()):
            raise ValueError("Invalid cosine")
        genuine = scores.pop(writer)
        first, second = sorted(scores.values(), reverse=True)[:2]
        if genuine == first:
            raise ValueError("Ambiguous first place")
        winner, runner_up = sorted((genuine, first, second), reverse=True)[:2]
        qualifies = winner - runner_up >= cutoff
        correct += genuine > first
        passing += qualifies
        hits += qualifies and genuine > first
        absent += first - second >= cutoff
    if len(queries) != 151:
        raise ValueError("Expected 151 searches")
    return cutoff, correct, passing, hits, absent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    lead, correct, passing, hits, absent = evaluate(parser.parse_args().folder)
    print(f"Minimum similarity lead {lead:.17g}")
    print(f"Correct {correct}/151, correct among qualifying {hits}/{passing}, absent qualifying {absent}/151")
