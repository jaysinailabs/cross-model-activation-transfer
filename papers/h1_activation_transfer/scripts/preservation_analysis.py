"""Preservation decomposition and norm-matched comparisons for the H1 rerun.

This script adds three analyses on top of the locked final result files.  It
starts no model runs and reads nothing but the frozen result JSONs.

1. Preservation decomposition.  Aggregate containment deltas can stay flat
   while the set of answered prompts turns over.  For every condition we count,
   relative to the no-injection baseline and on the same prompts, how many
   baseline containment hits are retained, how many are lost, and how many new
   hits appear, plus the share of generations that are byte-identical to the
   no-injection output.

2. Norm-matched and signal-specificity comparisons.  Uncorrected replacement
   inserts at the translated norm (about 0.85) while the same-norm random, zero
   and both shuffled controls do not, so a difference between them need not be
   a difference in content.  The informative pairings hold the inserted norm at
   the receiver's native scale: scale-corrected replacement, same-norm random,
   and the two shuffled controls all run with ``replace_scale_corrected`` at
   alpha 1.0 and inject at a mean norm of about 68.7.  The
   ``replace_vs_shuffled_translation`` row is emitted for completeness but is
   NOT norm-matched and should not be read as a content comparison.

3. Clustered prompt-level intervals for every condition against both reference
   conditions, so that one interval definition covers the whole comparison
   table.

4. An exhaustive inventory of the word-boundary containment hits produced by
   the replacement-style conditions, with the gold answer and the generation
   for every hit.  These comparisons sit at the metric floor, so the inventory
   is small enough to publish in full and is the only way to see what a hit
   there actually is.  Alongside it we report four structural counts that need
   no judgement about correctness: how many distinct prompts carry the hits,
   how many hits share a single generation stem, how many have every gold
   occurrence adjacent to a capitalised word (a proxy for the gold appearing
   inside a longer proper name), and how many of the full-``n`` shuffle's hits
   fall on prompts that the shuffle left paired with themselves.

Metric definitions are imported from ``summarize_results.py`` and the interval
and TOST machinery from ``equivalence_analysis.py``, so this script cannot
drift from the numbers in the main tables.

Usage::

    python scripts/preservation_analysis.py \
        --results-dir results/final \
        --results-dir results/final_strict_controls \
        --out results/preservation_analysis.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))

import equivalence_analysis as EA  # noqa: E402
from compare_results import load_results  # noqa: E402


def _load_metrics_module():
    spec = importlib.util.spec_from_file_location(
        "h1_summarize_results", _SCRIPTS / "summarize_results.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


SR = _load_metrics_module()

METRIC_FNS = {
    "word_boundary_contains": SR.word_boundary_contains,
    "legacy_contains": SR.legacy_contains,
}

CONDITION_ORDER = (
    "nl_relay",
    "b_to_b_self_inject",
    "additive",
    "best_alpha",
    "replace",
    "scale_corrected",
    "same_norm_random",
    "zero_replacement",
    "shuffled_translation",
    "shuffled_translation_strict_matched",
)

# The informative pairings hold the receiver-norm scale fixed.  Scale-corrected
# replacement, the same-norm random control and both shuffled controls all
# insert vectors at the native receiver norm, so differences between them vary
# content rather than magnitude.  ("replace", "shuffled_translation") is the
# one exception: it is not norm-matched and is kept only for completeness.
EXTRA_PAIRWISE = (
    ("scale_corrected", "same_norm_random"),
    ("shuffled_translation", "same_norm_random"),
    ("scale_corrected", "shuffled_translation"),
    ("scale_corrected", "shuffled_translation_strict_matched"),
    ("scale_corrected", "zero_replacement"),
    ("replace", "shuffled_translation"),
    ("shuffled_translation", "shuffled_translation_strict_matched"),
)


# Comparisons recomputed on the strict matched shuffle's 383-prompt subset, so
# that the strict contrast and the two contrasts against the random control
# rest on the same prompts.  The full-n versions above include the 13 prompts
# the full-n shuffle left paired with themselves.
STRICT_SUBSET_PAIRWISE = (
    ("scale_corrected", "same_norm_random"),
    ("shuffled_translation_strict_matched", "same_norm_random"),
    ("scale_corrected", "shuffled_translation_strict_matched"),
)
STRICT_CONDITION = "shuffled_translation_strict_matched"


def _clustered_deltas(
    runs_a: list[dict[str, Any]], runs_b: list[dict[str, Any]], metric: str
) -> list[float]:
    """Per-prompt deltas averaged over paired runs, as in ``EA.analyze_pairwise``."""

    delta_maps = [
        EA.paired_delta_map(EA.metric_vector(a, metric), EA.metric_vector(b, metric))
        for a, b in EA.pair_runs(runs_a, runs_b)
    ]
    ids = sorted(set.intersection(*(set(m) for m in delta_maps)))
    return [fmean(float(m[sid]) for m in delta_maps) for sid in ids]


def sign_test(deltas: list[float]) -> dict[str, Any]:
    """Exact two-sided sign test over the prompts with a non-zero delta."""

    nonzero = [d for d in deltas if abs(d) > 1e-12]
    pos = sum(1 for d in nonzero if d > 0)
    n = len(nonzero)
    k = min(pos, n - pos)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {
        "nonzero_prompts": n,
        "positive": pos,
        "negative": n - pos,
        "sign_test_p_two_sided": p,
    }


def _restrict(runs: list[dict[str, Any]], ids: set[Any]) -> list[dict[str, Any]]:
    return [
        {**run, "per_sample": [r for r in run["per_sample"] if r["sample_id"] in ids]}
        for run in runs
    ]


def strict_subset_comparisons(
    by_condition: dict[str, list[dict[str, Any]]], *, margins: tuple[float, ...]
) -> dict[str, Any]:
    if STRICT_CONDITION not in by_condition:
        return {}
    ids = set.intersection(
        *({r["sample_id"] for r in run["per_sample"]} for run in by_condition[STRICT_CONDITION])
    )
    metric = "word_boundary_contains"
    fn = METRIC_FNS[metric]
    out: dict[str, Any] = {"n_prompts": len(ids), "metric": metric, "hits": {}, "pairwise": {}}
    names = {c for pair in STRICT_SUBSET_PAIRWISE for c in pair}
    restricted = {c: _restrict(by_condition[c], ids) for c in names if c in by_condition}
    for c, runs in sorted(restricted.items()):
        out["hits"][c] = {
            "hits": sum(
                sum(1 for r in run["per_sample"] if fn(str(r.get("prediction", "")), str(r["gold"])))
                for run in runs
            ),
            "evaluations": sum(len(run["per_sample"]) for run in runs),
            "runs": len(runs),
        }
    for a, b in STRICT_SUBSET_PAIRWISE:
        if a not in restricted or b not in restricted:
            continue
        out["pairwise"][f"{a}_vs_{b}"] = {
            "clustered": EA.analyze_pairwise(
                restricted[a], restricted[b], metric, margins=margins
            )["clustered"],
            "sign_test": sign_test(_clustered_deltas(restricted[a], restricted[b], metric)),
        }
    return out


def hit_table(run: dict[str, Any], metric: str) -> dict[str, tuple[bool, str]]:
    fn = METRIC_FNS[metric]
    out = {}
    for row in run["per_sample"]:
        prediction = str(row.get("prediction", ""))
        out[str(row["sample_id"])] = (fn(prediction, str(row["gold"])), prediction)
    return out


def preservation(
    runs: list[dict[str, Any]], baseline: dict[str, Any], metric: str
) -> dict[str, Any]:
    base = hit_table(baseline, metric)
    per_run = []
    for run in sorted(runs, key=lambda r: (r.get("seed") is None, r.get("seed"))):
        cond = hit_table(run, metric)
        ids = [i for i in base if i in cond]
        per_run.append(
            {
                "seed": run.get("seed"),
                "n": len(ids),
                "baseline_hits": sum(1 for i in ids if base[i][0]),
                "retained": sum(1 for i in ids if base[i][0] and cond[i][0]),
                "lost": sum(1 for i in ids if base[i][0] and not cond[i][0]),
                "gained": sum(1 for i in ids if not base[i][0] and cond[i][0]),
                "identical_predictions": sum(1 for i in ids if base[i][1] == cond[i][1]),
            }
        )
    keys = ("n", "baseline_hits", "retained", "lost", "gained", "identical_predictions")
    mean = {k: fmean([r[k] for r in per_run]) for k in keys}
    mean["identical_prediction_rate"] = mean["identical_predictions"] / mean["n"]
    return {"per_run": per_run, "mean": mean}


_CAPITALISED = re.compile(r"^[A-Z][A-Za-z.&]*$")

# Conditions whose containment hits are few enough to inventory exhaustively.
FLOOR_CONDITIONS = (
    "scale_corrected",
    "shuffled_translation",
    "shuffled_translation_strict_matched",
    "replace",
    "zero_replacement",
)

# Groups compared on the structural statistics below.  The point of the
# comparison is to check whether the reference conditions' hits are the same
# kind of object as the surviving hits of the replacement conditions, which is
# not something the aggregate rates can tell us.
STRUCTURE_GROUPS = {
    "no_inject": ("no_inject",),
    "nl_relay": ("nl_relay",),
    "additive": ("additive",),
    "replacement_style": FLOOR_CONDITIONS,
}

# Two post-hoc patterns, and reported as such: each was written after
# inspecting hits, so neither is a test.  Each detects ONE template family, so
# the counts are not a general comparison of templating rates between groups --
# a group can be template-driven through a family neither regex names.
#
# _STEM_FAMILY: the recurring stem in the replacement conditions' hits ("The
# United States, Canada and Australia are all part of this region called
# ..."), in which the gold answer is slotted into a fixed and factually wrong
# assertion.
#
# _SLOT_FAMILY: a template found in the baseline's hits ("We chose the
# <gold> Framework because it has been proven ...").  It is included because
# it is a counter-example to reading a low prefix-collision count as absence
# of templating: the slot sits inside the first 60 characters, so members of
# this family never share a 60-character prefix.
_STEM_FAMILY = re.compile(r"are all (?:part of|on) ", re.IGNORECASE)
_SLOT_FAMILY = re.compile(r"\bwe chose the\b", re.IGNORECASE)


def _gold_occurrences_are_name_embedded(prediction: str, gold: str) -> bool | None:
    """Is every word-boundary occurrence of *gold* adjacent to a capitalised word?

    This is a deliberately crude proxy for "the gold string appears only inside
    a longer proper name" (``United States Department of Agriculture`` for the
    gold ``agriculture``).  The rule is fixed in advance and applied uniformly;
    it is reported as a structural count, not as a correctness judgement.
    Returns ``None`` when the gold does not occur at all.
    """
    found = False
    all_embedded = True
    for match in re.finditer(r"\b" + re.escape(gold) + r"\b", prediction, re.IGNORECASE):
        found = True
        before = prediction[: match.start()].split()
        after = prediction[match.end() :].split()
        prev = before[-1] if before else ""
        nxt = after[0] if after else ""
        embedded = bool(
            (prev and _CAPITALISED.match(prev) and not prev.endswith("."))
            or (nxt and _CAPITALISED.match(nxt))
        )
        all_embedded = all_embedded and embedded
    return all_embedded if found else None


def _collect_hits(
    by_condition: dict[str, list[dict[str, Any]]],
    conditions: tuple[str, ...],
    metric: str,
) -> list[dict[str, Any]]:
    fn = METRIC_FNS[metric]
    span_fn = getattr(SR, "first_answer_span_match", None)
    hits: list[dict[str, Any]] = []
    for condition in conditions:
        if condition not in by_condition:
            continue
        runs = sorted(
            by_condition[condition], key=lambda r: (r.get("seed") is None, r.get("seed"))
        )
        for run in runs:
            for row in run["per_sample"]:
                prediction = str(row.get("prediction", ""))
                gold = str(row["gold"])
                if not fn(prediction, gold):
                    continue
                hits.append(
                    {
                        "condition": condition,
                        "seed": run.get("seed"),
                        "sample_id": str(row["sample_id"]),
                        "gold": gold,
                        "prediction": prediction,
                        "shuffle_self_fallback": bool(row.get("shuffle_self_fallback")),
                        "name_embedded": bool(
                            _gold_occurrences_are_name_embedded(prediction, gold)
                        ),
                        "first_answer_span": bool(span_fn(prediction, gold))
                        if span_fn is not None
                        else None,
                        "stem_family": bool(_STEM_FAMILY.search(prediction[:120])),
                        "slot_family": bool(_SLOT_FAMILY.search(prediction[:120])),
                    }
                )
    return hits


def _opportunity(
    by_condition: dict[str, list[dict[str, Any]]], conditions: tuple[str, ...]
) -> tuple[int, int]:
    """Runs and evaluated rows available to *conditions*.

    Hit counts pooled over conditions and seeds are record counts, not rates.
    A group evaluated over 13 condition-by-seed runs has thirteen times the
    opportunity to register a hit that a single deterministic reference run
    has, so the two groups' pooled counts are not directly comparable and the
    denominators have to travel with them.
    """
    runs = 0
    rows = 0
    for condition in conditions:
        for run in by_condition.get(condition, []):
            runs += 1
            rows += len(run["per_sample"])
    return runs, rows


def _structure(
    hits: list[dict[str, Any]],
    by_condition: dict[str, list[dict[str, Any]]] | None = None,
    conditions: tuple[str, ...] = (),
) -> dict[str, Any]:
    stems = Counter(h["prediction"][:60] for h in hits)
    top_stem, top_stem_count = stems.most_common(1)[0] if stems else ("", 0)
    prompts = len({h["sample_id"] for h in hits})

    # The pooled prefix count above spans seeds and conditions, so it counts
    # the same generation several times.  Within a single run a prefix
    # collision is instead a statement about distinct prompts, which is what
    # a concentration claim needs.
    within_run: dict[tuple[str, Any], dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for hit in hits:
        within_run[(hit["condition"], hit.get("seed"))][hit["prediction"][:60]].add(
            hit["sample_id"]
        )
    max_within_run = max(
        (max(len(ids) for ids in stems_.values()) for stems_ in within_run.values()),
        default=0,
    )

    out = {
        "hits": len(hits),
        "distinct_prompts": prompts,
        "hits_per_prompt": (len(hits) / prompts) if prompts else 0.0,
        "most_common_stem_count": top_stem_count,
        "most_common_stem": top_stem,
        "most_common_stem_prompts": len(
            {h["sample_id"] for h in hits if h["prediction"][:60] == top_stem}
        )
        if top_stem
        else 0,
        "max_prompts_sharing_prefix_within_run": max_within_run,
        "name_embedded": sum(1 for h in hits if h["name_embedded"]),
        "first_answer_span": sum(1 for h in hits if h["first_answer_span"]),
        "stem_family_posthoc": sum(1 for h in hits if h["stem_family"]),
        "slot_family_posthoc": sum(1 for h in hits if h.get("slot_family")),
    }
    if by_condition is not None:
        out["runs"], out["evaluations"] = _opportunity(by_condition, conditions)
    return out


def hit_inventory(
    by_condition: dict[str, list[dict[str, Any]]], metric: str = "word_boundary_contains"
) -> dict[str, Any]:
    """Containment hits of the floor conditions and of the reference conditions.

    The floor conditions' hits are listed in full.  The reference conditions'
    hits are listed too for ``no_inject``, whose 35 hits define the baseline
    rate, and summarised structurally for the rest.  The structural statistics
    answer a question the aggregate rates cannot: whether the hits that survive
    a replacement condition are the same kind of object as the baseline's.
    """
    hits = _collect_hits(by_condition, FLOOR_CONDITIONS, metric)
    shuffle_hits = [h for h in hits if h["condition"] == "shuffled_translation"]

    structure = {
        name: _structure(_collect_hits(by_condition, conds, metric), by_condition, conds)
        for name, conds in STRUCTURE_GROUPS.items()
    }

    counts = _structure(hits, by_condition, FLOOR_CONDITIONS)
    counts["shuffle_hits"] = len(shuffle_hits)
    counts["shuffle_hits_on_self_paired_prompts"] = sum(
        1 for h in shuffle_hits if h["shuffle_self_fallback"]
    )

    # The strict matched shuffle re-evaluates the full-n shuffle's donors on a
    # 383-prompt subset and agrees with it there, so its hits are duplicates of
    # full-shuffle records rather than independent events.  The pooled counts
    # above keep them because the two conditions are reported separately; this
    # duplicate-free view is what a concentration claim may use.
    deduped_conditions = tuple(
        c for c in FLOOR_CONDITIONS if c != "shuffled_translation_strict_matched"
    )
    deduped = [h for h in hits if h["condition"] != "shuffled_translation_strict_matched"]
    duplicated = sum(
        1
        for h in hits
        if h["condition"] == "shuffled_translation_strict_matched"
        and any(
            o["condition"] == "shuffled_translation"
            and o["sample_id"] == h["sample_id"]
            and o.get("seed") == h.get("seed")
            and o["prediction"] == h["prediction"]
            for o in hits
        )
    )
    counts["strict_shuffle_hits_duplicating_full_shuffle"] = duplicated
    counts["deduplicated"] = _structure(deduped, by_condition, deduped_conditions)
    return {
        "metric": metric,
        "hits": hits,
        "baseline_hits": _collect_hits(by_condition, ("no_inject",), metric),
        "counts": counts,
        "structure": structure,
    }


def build(results: list[dict[str, Any]], *, margins: tuple[float, ...]) -> dict[str, Any]:
    by_condition: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        by_condition.setdefault(str(result.get("condition")), []).append(result)

    report: dict[str, Any] = {
        "metrics": list(METRIC_FNS),
        "margins": list(margins),
        "hit_counts": {},
        "preservation": {},
        "extra_pairwise": {},
        "clustered_vs_baseline": {},
        "strict_subset": {},
        "hit_inventory": {},
    }

    # Absolute hit counts. Near the metric floor an interval can exclude zero
    # while resting on a handful of prompts, so the counts belong next to it.
    for condition, runs in sorted(by_condition.items()):
        block = {}
        for metric in METRIC_FNS:
            total = sum(
                sum(1 for row in run["per_sample"]
                    if METRIC_FNS[metric](str(row.get("prediction", "")), str(row["gold"])))
                for run in runs
            )
            block[metric] = {
                "hits": total,
                "evaluations": sum(len(run["per_sample"]) for run in runs),
                "runs": len(runs),
            }
        report["hit_counts"][condition] = block

    no_inject = by_condition["no_inject"][0]
    report["preservation"]["no_inject"] = {
        metric: preservation([no_inject], no_inject, metric) for metric in METRIC_FNS
    }
    for condition in CONDITION_ORDER:
        if condition not in by_condition:
            continue
        report["preservation"][condition] = {
            metric: preservation(by_condition[condition], no_inject, metric)
            for metric in METRIC_FNS
        }

    for cond_a, cond_b in EXTRA_PAIRWISE:
        if cond_a not in by_condition or cond_b not in by_condition:
            continue
        report["extra_pairwise"][f"{cond_a}_vs_{cond_b}"] = {
            metric: {
                **EA.analyze_pairwise(
                    by_condition[cond_a], by_condition[cond_b], metric, margins=margins
                ),
                "sign_test": sign_test(
                    _clustered_deltas(by_condition[cond_a], by_condition[cond_b], metric)
                ),
            }
            for metric in METRIC_FNS
        }

    report["strict_subset"] = strict_subset_comparisons(by_condition, margins=margins)

    for baseline_name in ("no_inject", "nl_relay"):
        baseline = by_condition[baseline_name][0]
        block: dict[str, Any] = {}
        for condition in CONDITION_ORDER:
            if condition not in by_condition or condition == baseline_name:
                continue
            block[condition] = {
                metric: EA.analyze_condition(
                    by_condition[condition],
                    baseline,
                    metric,
                    margins=margins,
                    n_boot=0,
                )["clustered"]
                for metric in METRIC_FNS
            }
        report["clustered_vs_baseline"][baseline_name] = block

    report["hit_inventory"] = hit_inventory(by_condition)
    return report


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Preservation Decomposition and Norm-Matched Comparisons",
        "",
        "Generated by `scripts/preservation_analysis.py` from the locked final",
        "result files. No model runs are performed.",
        "",
        "## Absolute containment hits (word-boundary)",
        "",
        "| Condition | Runs | Evaluations | Hits |",
        "| --- | ---: | ---: | ---: |",
    ]
    for condition, block in report["hit_counts"].items():
        h = block["word_boundary_contains"]
        lines.append(
            "| {c} | {r} | {e} | {h} |".format(
                c=condition, r=h["runs"], e=h["evaluations"], h=h["hits"]
            )
        )
    lines += [
        "",
        "## Preservation against no-injection (word-boundary containment)",
        "",
        "| Condition | Runs | N | Baseline hits | Retained | Lost | Gained | Identical predictions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition, block in report["preservation"].items():
        m = block["word_boundary_contains"]["mean"]
        runs = len(block["word_boundary_contains"]["per_run"])
        lines.append(
            "| {c} | {r} | {n:.0f} | {b:.1f} | {ret:.1f} | {lost:.1f} | {g:.1f} | {p:.1%} |".format(
                c=condition,
                r=runs,
                n=m["n"],
                b=m["baseline_hits"],
                ret=m["retained"],
                lost=m["lost"],
                g=m["gained"],
                p=m["identical_prediction_rate"],
            )
        )
    lines += [
        "",
        "## Additional clustered pairwise comparisons",
        "",
        "| Pair | Metric | N | Delta (pp) | 90% CI (pp) | Non-zero prompts (+/-) | Sign test p |",
        "| --- | --- | ---: | ---: | --- | --- | ---: |",
    ]
    for pair, metrics in report["extra_pairwise"].items():
        for metric, value in metrics.items():
            c = value["clustered"]
            t = value["sign_test"]
            lines.append(
                "| {pair} | {metric} | {n} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] "
                "| {nz} ({p}/{m}) | {sp:.4f} |".format(
                    pair=pair,
                    metric=metric,
                    n=c["n"],
                    d=100 * c["mean_delta"],
                    lo=100 * c["ci90_low"],
                    hi=100 * c["ci90_high"],
                    nz=t["nonzero_prompts"],
                    p=t["positive"],
                    m=t["negative"],
                    sp=t["sign_test_p_two_sided"],
                )
            )
    ss = report.get("strict_subset") or {}
    if ss:
        lines += [
            "",
            f"## Norm-matched comparisons on the strict {ss['n_prompts']}-prompt subset",
            "",
            "| Condition | Runs | Evaluations | Hits |",
            "| --- | ---: | ---: | ---: |",
        ]
        for c, h in ss["hits"].items():
            lines.append(f"| {c} | {h['runs']} | {h['evaluations']} | {h['hits']} |")
        lines += [
            "",
            "| Pair | N | Delta (pp) | 90% CI (pp) | Non-zero prompts (+/-) | Sign test p |",
            "| --- | ---: | ---: | --- | --- | ---: |",
        ]
        for pair, v in ss["pairwise"].items():
            c, t = v["clustered"], v["sign_test"]
            lines.append(
                "| {pair} | {n} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {nz} ({p}/{m}) | {sp:.4f} |".format(
                    pair=pair, n=c["n"], d=100 * c["mean_delta"],
                    lo=100 * c["ci90_low"], hi=100 * c["ci90_high"],
                    nz=t["nonzero_prompts"], p=t["positive"], m=t["negative"],
                    sp=t["sign_test_p_two_sided"],
                )
            )
    lines += [
        "",
        "## Clustered prompt-level intervals against both reference conditions",
        "",
        "| Baseline | Condition | Metric | N | Delta (pp) | 90% CI (pp) |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for baseline, block in report["clustered_vs_baseline"].items():
        for condition, metrics in block.items():
            for metric, c in metrics.items():
                lines.append(
                    "| {b} | {c} | {metric} | {n} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] |".format(
                        b=baseline,
                        c=condition,
                        metric=metric,
                        n=c["n"],
                        d=100 * c["mean_delta"],
                        lo=100 * c["ci90_low"],
                        hi=100 * c["ci90_high"],
                    )
                )
    inv = report.get("hit_inventory") or {}
    if inv:
        c = inv["counts"]
        lines += [
            "",
            "## Containment-hit inventory for the floor conditions",
            "",
            f"{c['hits']} hits on {c['distinct_prompts']} distinct prompts. "
            f"{c['most_common_stem_count']} of them share a single 60-character "
            f"generation stem. {c['name_embedded']} have every gold occurrence "
            "adjacent to a capitalised word. "
            f"{c['shuffle_hits_on_self_paired_prompts']} of the full-n shuffle's "
            f"{c['shuffle_hits']} hits fall on prompts it left paired with themselves.",
            "",
            "| Condition | Seed | Prompt | Gold | Generation |",
            "| --- | ---: | --- | --- | --- |",
        ]
        for h in inv["hits"]:
            gen = " ".join(h["prediction"].split())[:120]
            lines.append(
                "| {c} | {s} | {p} | {g} | {t} |".format(
                    c=h["condition"],
                    s=h["seed"] if h["seed"] is not None else "-",
                    p=h["sample_id"],
                    g=h["gold"].replace("|", "\\|"),
                    t=gen.replace("|", "\\|"),
                )
            )
        lines += [
            "",
            "### Structure of the containment hits, by group",
            "",
            "Hits are pooled over each group's condition-by-seed runs, so the",
            "run and evaluation columns are needed to read the rest: a group",
            "with thirteen runs has thirteen times the opportunity to register",
            "a hit that a single deterministic reference run has. For the same",
            "reason the prefix column counts distinct prompts sharing a prefix",
            "*within one run*, not pooled records. The two template columns are",
            "post-hoc and each detects one family only, so they are not a",
            "comparison of templating rates; the others are fixed rules",
            "applied uniformly.",
            "",
            "| Group | Runs | Evals | Hits | Prompts | Max prompts/prefix in a run | Cap.-adjacent | First-span | Stem family | Slot family |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, st in inv["structure"].items():
            lines.append(
                "| {n} | {u} | {v} | {h} | {p} | {w} | {e}/{h} | {f}/{h} | {m}/{h} | {q}/{h} |".format(
                    n=name, u=st.get("runs", ""), v=st.get("evaluations", ""),
                    h=st["hits"], p=st["distinct_prompts"],
                    w=st["max_prompts_sharing_prefix_within_run"],
                    e=st["name_embedded"], f=st["first_answer_span"],
                    m=st["stem_family_posthoc"], q=st["slot_family_posthoc"],
                )
            )
        dd = inv["counts"]["deduplicated"]
        lines += [
            "",
            "The replacement group's pooled top prefix ({s} records) covers {t}".format(
                s=inv["counts"]["most_common_stem_count"],
                t=inv["counts"]["most_common_stem_prompts"],
            ),
            "distinct prompts, and {d} of the strict matched shuffle's hits".format(
                d=inv["counts"]["strict_shuffle_hits_duplicating_full_shuffle"],
            ),
            "duplicate full-shuffle records on the subset the two share.",
            "Dropping that duplicated condition leaves {h} hits on {p} prompts".format(
                h=dd["hits"], p=dd["distinct_prompts"],
            ),
            "over {v} evaluations, with a top pooled prefix of {s}.".format(
                v=dd["evaluations"], s=dd["most_common_stem_count"],
            ),
        ]
        lines += [
            "",
            "### The no-injection baseline hits in full",
            "",
            "| Prompt | Gold | Name-emb. | Generation |",
            "| --- | --- | :-: | --- |",
        ]
        for h in inv["baseline_hits"]:
            gen = " ".join(h["prediction"].split())[:120]
            lines.append(
                "| {p} | {g} | {e} | {t} |".format(
                    p=h["sample_id"],
                    g=h["gold"].replace("|", "\\|"),
                    e="yes" if h["name_embedded"] else "",
                    t=gen.replace("|", "\\|"),
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_clustered_csv(path: Path, report: dict[str, Any]) -> None:
    """Per-prompt clustered intervals in the column layout the figure script reads."""
    import csv

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["condition", "baseline", "metric", "n_prompts", "delta_mean", "ci90_low", "ci90_high"]
        )
        for baseline, block in report["clustered_vs_baseline"].items():
            for condition, metrics in block.items():
                for metric, c in metrics.items():
                    writer.writerow(
                        [
                            condition,
                            baseline,
                            metric,
                            c["n"],
                            c["mean_delta"],
                            c["ci90_low"],
                            c["ci90_high"],
                        ]
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, action="append", required=True)
    parser.add_argument("--direction", default="fwd")
    parser.add_argument(
        "--out", type=Path, default=Path("results/preservation_analysis.json")
    )
    parser.add_argument("--margins", type=float, nargs="+", default=[0.05, 0.03])
    args = parser.parse_args()

    results = load_results(args.results_dir, direction=args.direction)
    report = build(results, margins=tuple(args.margins))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.out.with_suffix(".md"), report)
    csv_path = args.out.with_name(args.out.stem + "_clustered_by_condition.csv")
    write_clustered_csv(csv_path, report)
    print(f"wrote {args.out}, {args.out.with_suffix('.md')} and {csv_path}")


if __name__ == "__main__":
    main()
