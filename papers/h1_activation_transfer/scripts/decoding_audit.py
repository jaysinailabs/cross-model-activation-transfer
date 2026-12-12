"""Audit canonical gold-token trigrams and stored containment hits, without model inference.

Run with --tokenizer-json pointing to the local EleutherAI/pythia-410m tokenizer.json.
The candidate is one ASCII space followed by the original gold string. A collision
for this spelling does not rule out other strings credited by the scoring rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from summarize_results import word_boundary_contains
from validate_final_results import (
    EXPECTED_HASH,
    STRICT_MATCHED_CONDITION,
    actual_run_key,
    expected_run_keys,
    load_results,
)

PAPER = Path(__file__).resolve().parents[1]
CLEAN_EVAL = PAPER.parents[1] / "data/tasks/multi_hop_reasoning/clean_eval.jsonl"
RESULTS = PAPER / "results"


def trigram_collisions(prompt: list[int], answer: list[int]) -> tuple[bool, bool]:
    """Distinguish trigrams within the answer from conflicts if it starts immediately."""
    seen = set(zip(prompt, prompt[1:], prompt[2:]))
    internal = any(t in seen for t in zip(answer, answer[1:], answer[2:]))
    continuation = prompt[-2:] + answer
    for trigram in zip(continuation, continuation[1:], continuation[2:]):
        if trigram in seen:
            return internal, True
        seen.add(trigram)
    return internal, False


def audit(tokenizer_json: Path) -> dict:
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    data = CLEAN_EVAL.read_bytes()
    if hashlib.sha256(data).hexdigest() != EXPECTED_HASH:
        raise ValueError("Unexpected clean evaluation file")
    samples = {r["clean_eval_id"]: r for r in map(json.loads, data.splitlines())}
    runs = load_results([RESULTS / "final", RESULTS / "final_strict_controls"])
    expected = expected_run_keys(include_strict_matched=True)
    if len(runs) != len(expected) or {actual_run_key(r) for r in runs} != expected:
        raise ValueError("Expected one archived forward run per condition and seed")

    relay_run = next(run for run in runs if run["condition"] == "nl_relay")
    relays = {row["sample_id"]: row["relay"] for row in relay_run["per_sample"]}
    lengths = {"full_input": {}, "nl_relay": {}}
    overlaps = {mode: {"internal": 0, "immediate_continuation": 0} for mode in lengths}
    gold_lengths = {}
    for sid, sample in samples.items():
        suffix = "\nQ: " + sample["question"] + "\nA:"
        prompts = {
            "full_input": "Context: " + sample["context"] + suffix,
            "nl_relay": relays[sid] + suffix,
        }
        candidate = " " + sample["answer"]
        answer_ids = tokenizer.encode(candidate, add_special_tokens=False).ids
        gold_lengths[sid] = len(answer_ids)
        for mode, prompt in prompts.items():
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            joined_ids = tokenizer.encode(prompt + candidate, add_special_tokens=False).ids
            if joined_ids != prompt_ids + answer_ids:
                raise ValueError(f"Tokenization changes at the answer boundary for {mode}, {sid}")
            lengths[mode][sid] = len(prompt_ids)
            internal, immediate = trigram_collisions(prompt_ids, answer_ids)
            overlaps[mode]["internal"] += internal
            overlaps[mode]["immediate_continuation"] += immediate

    # The strict shuffle excludes singleton full-prompt length buckets.
    full_lengths = lengths["full_input"]
    bucket_sizes = Counter(full_lengths.values())
    strict_ids = {sid for sid, size in full_lengths.items() if bucket_sizes[size] > 1}
    counts = {}
    checked = 0
    for run in runs:
        condition = run["condition"]
        mode = "nl_relay" if condition == "nl_relay" else "full_input"
        rows = run["per_sample"]
        expected_ids = strict_ids if condition == STRICT_MATCHED_CONDITION else samples.keys()
        if len(rows) != len(expected_ids) or {r["sample_id"] for r in rows} != expected_ids:
            raise ValueError(f"Unexpected sample IDs in {run['_file']}")
        config = run["config"]
        if (
            config["clean_eval_hash"] != EXPECTED_HASH
            or config["generation"]["no_repeat_ngram_size"] != 3
        ):
            raise ValueError(f"Unexpected decoding protocol in {run['_file']}")
        groups = counts.setdefault(condition, {})
        for row in rows:
            sid = row["sample_id"]
            if row["prompt_mode"] != mode or row["prompt_len_b"] != lengths[mode][sid]:
                raise ValueError(f"Receiver prompt mismatch in {run['_file']}, {sid}")
            if row["gold"] != samples[sid]["answer"]:
                raise ValueError(f"Gold mismatch in {run['_file']}, {sid}")
            checked += 1
            group = "1-2_tokens" if gold_lengths[sid] < 3 else "3+_tokens"
            tally = groups.setdefault(group, {"hits": 0, "evaluations": 0})
            tally["hits"] += word_boundary_contains(row["prediction"], row["gold"])
            tally["evaluations"] += 1

    return {
        "clean_eval_sha256": EXPECTED_HASH,
        "tokenizer_sha256": hashlib.sha256(tokenizer_json.read_bytes()).hexdigest(),
        "gold_encoding": "One ASCII space followed by the original gold, without special tokens",
        "prompt_count_per_mode": len(samples),
        "gold_token_length_histogram": dict(sorted(Counter(gold_lengths.values()).items())),
        "prompt_lengths_checked_across_runs": checked,
        "trigram_collisions_by_prompt": overlaps,
        "word_boundary_containment_by_evaluation": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=RESULTS / "decoding_audit.json")
    args = parser.parse_args()
    report = audit(args.tokenizer_json)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
