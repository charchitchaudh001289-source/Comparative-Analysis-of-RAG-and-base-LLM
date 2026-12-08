# ============================================================
# RAG vs BASE LLM - PAIRED STATISTICAL ANALYSIS SCRIPT
# ============================================================
#
# Reads final_evaluation_results1.json and computes:
#   1. Overall paired comparisons (Mean, Delta, 95% CI, Wins/Ties/Losses)
#   2. Category-by-category breakdown (normalized to 4 categories)
#   3. Operational tradeoff (Latency & Token overhead)
#   4. Top RAG failure cases (for qualitative error analysis)
#
# Uses Python standard library only (no extra packages required).
# ============================================================

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent      # 04_Evaluation/
PROJECT_ROOT = BASE_DIR.parent                  # RAG_vs_Base_LLM/

INPUT_PATH = PROJECT_ROOT / "final_evaluation_results1.json"
OUTPUT_SUMMARY_PATH = BASE_DIR / "analysis_summary.json"

AUTO_METRICS = ["exact_match", "token_f1", "semantic_similarity"]
JUDGE_METRICS = ["factual_correctness", "completeness", "relevance"]
ALL_METRICS = AUTO_METRICS + JUDGE_METRICS

CATEGORY_MAP = {
    "direct_factual": "Direct_Factual",
    "unanswerable": "Unanswerable",
    "Multi_Fact_Reasoning": "Reasoning_Across_Facts",
    "multi_fact": "Reasoning_Across_Facts",
    "multi_reasoning": "Reasoning_Across_Facts",
}


# ------------------------------------------------------------
# 2. STATISTICAL & LABEL HELPERS
# ------------------------------------------------------------

def normalize_category(raw_cat: str | None) -> str:
    """Normalizes contributor category labels into the 4 standard categories."""
    if not raw_cat:
        return "Uncategorized"
    cleaned = raw_cat.strip()
    return CATEGORY_MAP.get(cleaned, cleaned)


def t_critical_95(df: int) -> float:
    """Two-tailed 95% t-critical value without requiring scipy."""
    if df <= 0:
        return 0.0
    t_table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 30: 2.042, 40: 2.021, 50: 2.009, 60: 2.000,
        80: 1.990, 100: 1.984, 120: 1.980
    }
    if df in t_table:
        return t_table[df]
    if df > 120:
        return 1.960
    keys = sorted(t_table.keys())
    for i in range(len(keys) - 1):
        k1, k2 = keys[i], keys[i + 1]
        if k1 < df < k2:
            ratio = (df - k1) / (k2 - k1)
            return t_table[k1] + ratio * (t_table[k2] - t_table[k1])
    return 1.960


def paired_stats(base_vals: list[float], rag_vals: list[float]) -> dict:
    """Computes paired mean difference (RAG - Base), 95% CI, and W/T/L."""
    n = len(base_vals)
    if n == 0:
        return {}

    diffs = [r - b for b, r in zip(base_vals, rag_vals)]
    base_mean = statistics.mean(base_vals)
    rag_mean = statistics.mean(rag_vals)
    diff_mean = statistics.mean(diffs)

    if n > 1:
        diff_sd = statistics.stdev(diffs)
        se = diff_sd / math.sqrt(n)
        margin = t_critical_95(n - 1) * se
    else:
        diff_sd = 0.0
        margin = 0.0

    ci_low = diff_mean - margin
    ci_high = diff_mean + margin

    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = n - wins - losses

    significant = (ci_low > 0) or (ci_high < 0)

    return {
        "n": n,
        "base_mean": round(base_mean, 4),
        "rag_mean": round(rag_mean, 4),
        "mean_diff": round(diff_mean, 4),
        "diff_sd": round(diff_sd, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "significant_95": significant,
        "rag_wins": wins,
        "ties": ties,
        "rag_losses": losses
    }


def extract_metric(record: dict, system: str, metric: str) -> float:
    ev = record["evaluation"]
    if metric in AUTO_METRICS:
        return float(ev[system][metric])
    return float(ev["llm_judge"][system][metric])


# ------------------------------------------------------------
# 3. ANALYSIS SECTIONS
# ------------------------------------------------------------

def analyze_overall(records: list[dict]) -> dict:
    print("\n" + "=" * 78)
    print(f"1. OVERALL PAIRED ACCURACY COMPARISON (N = {len(records)})")
    print("=" * 78)
    header = f"{'Metric':<22} {'Base':>7} {'RAG':>7} {'Diff':>8} {'95% CI':>19} {'W/T/L':>12} {'Sig?'}"
    print(header)
    print("-" * 78)

    summary = {}
    for metric in ALL_METRICS:
        base_vals = [extract_metric(r, "base", metric) for r in records]
        rag_vals = [extract_metric(r, "rag", metric) for r in records]
        st = paired_stats(base_vals, rag_vals)
        summary[metric] = st

        ci_str = f"[{st['ci_95_low']:+.3f}, {st['ci_95_high']:+.3f}]"
        wtl_str = f"{st['rag_wins']}/{st['ties']}/{st['rag_losses']}"
        sig_str = "YES" if st["significant_95"] else "no"
        print(
            f"{metric:<22} {st['base_mean']:>7.3f} {st['rag_mean']:>7.3f} "
            f"{st['mean_diff']:>+8.3f} {ci_str:>19} {wtl_str:>12} {sig_str}"
        )

    return summary


def analyze_by_category(records: list[dict]) -> dict:
    print("\n" + "=" * 78)
    print("2. CATEGORY-BY-CATEGORY BREAKDOWN (Delta = RAG - Base)")
    print("=" * 78)

    grouped = defaultdict(list)
    for r in records:
        grouped[normalize_category(r.get("category"))].append(r)

    category_summary = {}
    for cat in sorted(grouped.keys()):
        cat_records = grouped[cat]
        category_summary[cat] = {}
        print(f"\n--- {cat} (n = {len(cat_records)}) ---")
        print(f"{'Metric':<22} {'Base':>7} {'RAG':>7} {'Diff':>8} {'95% CI':>19} {'W/T/L':>10}")

        for metric in ALL_METRICS:
            base_vals = [extract_metric(r, "base", metric) for r in cat_records]
            rag_vals = [extract_metric(r, "rag", metric) for r in cat_records]
            st = paired_stats(base_vals, rag_vals)
            category_summary[cat][metric] = st

            ci_str = f"[{st['ci_95_low']:+.3f}, {st['ci_95_high']:+.3f}]"
            wtl_str = f"{st['rag_wins']}/{st['ties']}/{st['rag_losses']}"
            print(
                f"{metric:<22} {st['base_mean']:>7.3f} {st['rag_mean']:>7.3f} "
                f"{st['mean_diff']:>+8.3f} {ci_str:>19} {wtl_str:>10}"
            )

    return category_summary


def analyze_operational(records: list[dict]) -> dict:
    print("\n" + "=" * 78)
    print("3. OPERATIONAL TRADEOFF: LATENCY & TOKEN USAGE")
    print("=" * 78)

    base_lat = [r["base"]["latency_sec"] for r in records if r["base"].get("latency_sec") is not None]
    rag_ret = [r["rag"]["retrieval_sec"] for r in records if r["rag"].get("retrieval_sec") is not None]
    rag_gen = [r["rag"]["generation_sec"] for r in records if r["rag"].get("generation_sec") is not None]
    rag_tot = [r["rag"]["total_latency_sec"] for r in records if r["rag"].get("total_latency_sec") is not None]

    base_in = [r["base"]["prompt_tokens"] for r in records if r["base"].get("prompt_tokens") is not None]
    base_out = [r["base"]["completion_tokens"] for r in records if r["base"].get("completion_tokens") is not None]
    rag_in = [r["rag"]["prompt_tokens"] for r in records if r["rag"].get("prompt_tokens") is not None]
    rag_out = [r["rag"]["completion_tokens"] for r in records if r["rag"].get("completion_tokens") is not None]

    lat_stats = paired_stats(base_lat, rag_tot) if len(base_lat) == len(rag_tot) else {}
    in_ratio = (statistics.mean(rag_in) / statistics.mean(base_in)) if base_in and rag_in else 0.0
    out_ratio = (statistics.mean(rag_out) / statistics.mean(base_out)) if base_out and rag_out else 0.0

    ops = {
        "latency_sec": {
            "base_mean": round(statistics.mean(base_lat), 3) if base_lat else None,
            "base_median": round(statistics.median(base_lat), 3) if base_lat else None,
            "rag_retrieval_mean": round(statistics.mean(rag_ret), 3) if rag_ret else None,
            "rag_generation_mean": round(statistics.mean(rag_gen), 3) if rag_gen else None,
            "rag_total_mean": round(statistics.mean(rag_tot), 3) if rag_tot else None,
            "rag_total_median": round(statistics.median(rag_tot), 3) if rag_tot else None,
            "paired_diff": lat_stats
        },
        "tokens": {
            "base_prompt_mean": round(statistics.mean(base_in), 1) if base_in else None,
            "base_completion_mean": round(statistics.mean(base_out), 1) if base_out else None,
            "rag_prompt_mean": round(statistics.mean(rag_in), 1) if rag_in else None,
            "rag_completion_mean": round(statistics.mean(rag_out), 1) if rag_out else None,
            "prompt_token_multiplier": round(in_ratio, 2),
            "completion_token_multiplier": round(out_ratio, 2),
            "total_base_prompt_tokens": sum(base_in),
            "total_base_completion_tokens": sum(base_out),
            "total_rag_prompt_tokens": sum(rag_in),
            "total_rag_completion_tokens": sum(rag_out)
        }
    }

    print(f"Base Latency (mean / median):        {ops['latency_sec']['base_mean']}s / {ops['latency_sec']['base_median']}s")
    print(f"RAG Retrieval Latency (mean):        {ops['latency_sec']['rag_retrieval_mean']}s")
    print(f"RAG Generation Latency (mean):       {ops['latency_sec']['rag_generation_mean']}s")
    print(f"RAG Total Latency (mean / median):   {ops['latency_sec']['rag_total_mean']}s / {ops['latency_sec']['rag_total_median']}s")
    if lat_stats:
        print(f"Latency Overhead (RAG - Base):       {lat_stats['mean_diff']:+.3f}s  (95% CI [{lat_stats['ci_95_low']:+.3f}, {lat_stats['ci_95_high']:+.3f}])")

    print("-" * 78)
    print(f"Base Avg Tokens (Input / Output):    {ops['tokens']['base_prompt_mean']} / {ops['tokens']['base_completion_mean']}")
    print(f"RAG  Avg Tokens (Input / Output):    {ops['tokens']['rag_prompt_mean']} / {ops['tokens']['rag_completion_mean']}")
    print(f"RAG Input Token Multiplier:          {ops['tokens']['prompt_token_multiplier']}x Base input tokens")
    print(f"Total Tokens (Base In/Out):          {ops['tokens']['total_base_prompt_tokens']:,} / {ops['tokens']['total_base_completion_tokens']:,}")
    print(f"Total Tokens (RAG  In/Out):          {ops['tokens']['total_rag_prompt_tokens']:,} / {ops['tokens']['total_rag_completion_tokens']:,}")

    return ops


def analyze_failures(records: list[dict], top_n: int = 10) -> list[dict]:
    print("\n" + "=" * 78)
    print(f"4. TOP FAILURE CASES (RAG Lost to Base OR RAG Factual Correctness <= 2)")
    print("=" * 78)

    failures = []
    for r in records:
        judge = r["evaluation"]["llm_judge"]
        base_fc = judge["base"]["factual_correctness"]
        rag_fc = judge["rag"]["factual_correctness"]
        diff_fc = rag_fc - base_fc

        if diff_fc < 0 or rag_fc <= 2:
            distances = r["rag"].get("distances", [])
            failures.append({
                "id": r["id"],
                "category": normalize_category(r.get("category")),
                "question": r["question"],
                "base_factual": base_fc,
                "rag_factual": rag_fc,
                "diff_factual": diff_fc,
                "rag_f1": round(r["evaluation"]["rag"]["token_f1"], 3),
                "rag_sem_sim": round(r["evaluation"]["rag"]["semantic_similarity"], 3),
                "min_retrieval_distance": round(min(distances), 4) if distances else None,
                "sources": r["rag"].get("sources", []),
                "judge_reasoning": judge.get("reasoning", "")
            })

    failures.sort(key=lambda x: (x["diff_factual"], x["rag_factual"]))

    print(f"Total flagged cases: {len(failures)} (showing top {min(top_n, len(failures))})\n")
    for f in failures[:top_n]:
        print(f"[{f['id']}] ({f['category']}) | Base FC: {f['base_factual']} vs RAG FC: {f['rag_factual']} (Diff: {f['diff_factual']:+d})")
        print(f"  Question:  {f['question']}")
        print(f"  Sources:   {f['sources']} | Min Distance: {f['min_retrieval_distance']}")
        print(f"  Reasoning: {f['judge_reasoning']}\n")

    return failures


# ------------------------------------------------------------
# 4. MAIN
# ------------------------------------------------------------

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Could not find {INPUT_PATH}")

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    overall = analyze_overall(records)
    by_category = analyze_by_category(records)
    operational = analyze_operational(records)
    failures = analyze_failures(records, top_n=10)

    output = {
        "total_questions": len(records),
        "overall_paired": overall,
        "by_category": by_category,
        "operational": operational,
        "flagged_failure_cases": failures
    }

    with open(OUTPUT_SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("=" * 78)
    print(f"Full summary saved to: {OUTPUT_SUMMARY_PATH}")
    print("=" * 78)


if __name__ == "__main__":
    main()