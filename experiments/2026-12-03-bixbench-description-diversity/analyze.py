"""Compare wording repetition before and after model-authored diversification."""

import argparse
import json
import re
from collections import Counter

import numpy as np
from orchestrate import ROOT, read, save, source_tasks
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


def normalized(instruction: str, case: dict) -> str:
    for path in sorted([*case["files"], case["answer_path"]], key=len, reverse=True):
        instruction = instruction.replace("/workspace/" + path, "FILEPATH")
        instruction = instruction.replace(path, "FILEPATH")
    instruction = re.sub(r"\d+", "NUMBER", instruction.lower())
    return " ".join(re.findall(r"[a-z_]+", instruction))


def metrics(texts: list[str], task_ids: list[str]) -> tuple[dict, list[dict]]:
    normalized_counts = Counter(texts)
    openings = Counter(" ".join(text.split()[:12]) for text in texts)
    matrix = TfidfVectorizer(
        ngram_range=(2, 4), min_df=1, dtype=np.float32
    ).fit_transform(texts)
    neighbors = NearestNeighbors(
        n_neighbors=2, metric="cosine", algorithm="brute", n_jobs=4
    )
    distance, indices = neighbors.fit(matrix).kneighbors(matrix)
    closest = []
    for index, (row_dist, row_indices) in enumerate(
        zip(distance, indices, strict=True)
    ):
        other = next((j for j, idx in enumerate(row_indices) if idx != index), 1)
        closest.append((1 - float(row_dist[other]), int(row_indices[other])))
    values = np.asarray([item[0] for item in closest])
    pairs = {}
    for index, (similarity, neighbor) in enumerate(closest):
        if similarity >= 0.92:
            pair = tuple(sorted([task_ids[index], task_ids[neighbor]]))
            pairs[pair] = {"task_ids": list(pair), "similarity": similarity}
    result = {
        "count": len(texts),
        "unique_normalized_instructions": len(normalized_counts),
        "largest_normalized_instruction_group": max(normalized_counts.values()),
        "unique_first_12_words": len(openings),
        "largest_first_12_words_group": max(openings.values()),
        "word_count_median": float(np.median([len(text.split()) for text in texts])),
        "nearest_word_2_to_4gram_tfidf_cosine": {
            "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)),
            "max": float(values.max()),
            "tasks_at_least_0.92": int((values >= 0.92).sum()),
        },
    }
    return result, sorted(pairs.values(), key=lambda row: -row["similarity"])


def analyze(limit: int) -> dict:
    tasks = source_tasks()[:limit]
    records = [
        read(ROOT / "run/records" / f"{source.task_id}.json") for source in tasks
    ]
    ids = [source.task_id for source in tasks]
    before = [normalized(source.instruction, source.case) for source in tasks]
    after = [
        normalized(row["instruction"], source.case)
        for source, row in zip(tasks, records, strict=True)
    ]
    old, _ = metrics(before, ids)
    new, pairs = metrics(after, ids)
    summary = {
        "before": old,
        "after": new,
        "author_models": dict(Counter(row["author_model"] for row in records)),
        "review_models": dict(Counter(row["review_model"] for row in records)),
        "accepted_revision_counts": dict(Counter(row["revision"] for row in records)),
        "presentation_counts": dict(Counter(row["presentation_id"] for row in records)),
        "all_reviews_accepted": all(row["review"]["accepted"] for row in records),
        "normalization": "Lowercase; replace actual file paths and digit sequences; strip punctuation; collapse whitespace.",
        "similarity": "Nearest other task under word 2-4-gram TF-IDF cosine; descriptive lexical metric, not semantic diversity.",
    }
    save(ROOT / f"run/diversity-{limit}.json", summary)
    save(ROOT / f"run/near-duplicates-{limit}.json", pairs)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()
    print(json.dumps(analyze(args.limit), indent=2))
