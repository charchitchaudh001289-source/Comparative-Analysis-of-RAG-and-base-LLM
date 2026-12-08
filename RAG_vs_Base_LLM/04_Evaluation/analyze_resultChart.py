# ============================================================
# RAG vs BASE LLM - VISUAL REPORT GENERATOR
# ============================================================
# Reads 04_Evaluation/analysis_summary.json and generates:
#   1. Four 300-DPI PNG charts in 04_Evaluation/charts/
#   2. A self-contained HTML report (04_Evaluation/visual_report.html)
#      ready to Print -> Save as PDF.
# ============================================================

import base64
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = BASE_DIR / "analysis_summary.json"
CHARTS_DIR = BASE_DIR / "charts"
REPORT_HTML_PATH = BASE_DIR / "visual_report.html"

CHARTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_COLOR = "#64748B"   # Slate grey
RAG_COLOR = "#2563EB"    # Blue
WIN_COLOR = "#16A34A"    # Green
TIE_COLOR = "#94A3B8"    # Light grey
LOSS_COLOR = "#DC2626"   # Red

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def pretty_label(key: str) -> str:
    return key.replace("_", " ").title().replace("F1", "F1")


def img_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


# ------------------------------------------------------------
# CHART 1: OVERALL ACCURACY (AUTO 0-1 & JUDGE 1-5)
# ------------------------------------------------------------
def plot_overall_accuracy(overall: dict) -> Path:
    auto_keys = ["exact_match", "token_f1", "semantic_similarity"]
    judge_keys = ["factual_correctness", "completeness", "relevance"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.35

    # Panel A: Automatic Metrics (0 to 1)
    x1 = np.arange(len(auto_keys))
    b1 = [overall[k]["base_mean"] for k in auto_keys]
    r1 = [overall[k]["rag_mean"] for k in auto_keys]
    bars_b1 = ax1.bar(x1 - width / 2, b1, width, label="Base LLM", color=BASE_COLOR)
    bars_r1 = ax1.bar(x1 + width / 2, r1, width, label="RAG LLM", color=RAG_COLOR)
    ax1.set_title("Automatic Metrics (0–1 Scale)", fontweight="bold", pad=12)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([pretty_label(k) for k in auto_keys])
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Mean Score")
    ax1.legend()
    ax1.bar_label(bars_b1, fmt="%.2f", padding=3, fontsize=9)
    ax1.bar_label(bars_r1, fmt="%.2f", padding=3, fontsize=9)

    # Panel B: LLM Judge Rubric (1 to 5)
    x2 = np.arange(len(judge_keys))
    b2 = [overall[k]["base_mean"] for k in judge_keys]
    r2 = [overall[k]["rag_mean"] for k in judge_keys]
    bars_b2 = ax2.bar(x2 - width / 2, b2, width, label="Base LLM", color=BASE_COLOR)
    bars_r2 = ax2.bar(x2 + width / 2, r2, width, label="RAG LLM", color=RAG_COLOR)
    ax2.set_title("LLM-as-a-Judge Rubric (1–5 Scale)", fontweight="bold", pad=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([pretty_label(k) for k in judge_keys])
    ax2.set_ylim(0, 5.6)
    ax2.set_ylabel("Mean Rubric Score")
    ax2.legend()
    ax2.bar_label(bars_b2, fmt="%.2f", padding=3, fontsize=9)
    ax2.bar_label(bars_r2, fmt="%.2f", padding=3, fontsize=9)

    fig.tight_layout()
    out = CHARTS_DIR / "01_overall_accuracy.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------
# CHART 2: CATEGORY BREAKDOWN (FACTUAL CORRECTNESS DELTA + 95% CI)
# ------------------------------------------------------------
def plot_category_breakdown(by_category: dict) -> Path:
    cats = sorted(by_category.keys())
    diffs = [by_category[c]["factual_correctness"]["mean_diff"] for c in cats]
    err_low = [diffs[i] - by_category[c]["factual_correctness"]["ci_95_low"] for i, c in enumerate(cats)]
    err_high = [by_category[c]["factual_correctness"]["ci_95_high"] - diffs[i] for i, c in enumerate(cats)]
    ns = [by_category[c]["factual_correctness"]["n"] for c in cats]

    y = np.arange(len(cats))
    colors = [WIN_COLOR if d >= 0 else LOSS_COLOR for d in diffs]

    fig, ax = plt.subplots(figsize=(9.5, max(3.8, len(cats) * 0.9)))
    ax.barh(y, diffs, xerr=[err_low, err_high], color=colors, alpha=0.85, capsize=5, height=0.55)
    ax.axvline(0, color="#0F172A", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{pretty_label(c)} (n={n})" for c, n in zip(cats, ns)])
    ax.set_xlabel("Paired Mean Difference: RAG − Base (95% Confidence Interval)")
    ax.set_title("Factual Correctness Gain by Question Category", fontweight="bold", pad=12)

    for i, d in enumerate(diffs):
        offset = 0.08 if d >= 0 else -0.08
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, i + 0.18, f"{d:+.2f}", va="center", ha=ha, fontsize=9, fontweight="bold")

    fig.tight_layout()
    out = CHARTS_DIR / "02_category_delta.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------
# CHART 3: WIN / TIE / LOSS DISTRIBUTION
# ------------------------------------------------------------
def plot_win_tie_loss(overall: dict) -> Path:
    metrics = [
        "factual_correctness", "completeness", "relevance",
        "semantic_similarity", "token_f1", "exact_match"
    ]
    labels = [pretty_label(m) for m in metrics]
    wins_pct, ties_pct, loss_pct = [], [], []

    for m in metrics:
        n = overall[m]["n"] or 1
        wins_pct.append(overall[m]["rag_wins"] / n * 100)
        ties_pct.append(overall[m]["ties"] / n * 100)
        loss_pct.append(overall[m]["rag_losses"] / n * 100)

    y = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(10, 4.6))

    ax.barh(y, wins_pct, color=WIN_COLOR, label="RAG Wins", height=0.58)
    ax.barh(y, ties_pct, left=wins_pct, color=TIE_COLOR, label="Ties", height=0.58)
    left_loss = [w + t for w, t in zip(wins_pct, ties_pct)]
    ax.barh(y, loss_pct, left=left_loss, color=LOSS_COLOR, label="Base Wins (RAG Loss)", height=0.58)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of Benchmark Questions (%)")
    ax.set_title("Query-by-Query Outcome Distribution (RAG vs. Base)", fontweight="bold", pad=12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False)

    for i in range(len(metrics)):
        if wins_pct[i] >= 8:
            ax.text(wins_pct[i] / 2, i, f"{wins_pct[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if ties_pct[i] >= 8:
            ax.text(wins_pct[i] + ties_pct[i] / 2, i, f"{ties_pct[i]:.0f}%", ha="center", va="center", color="#0F172A", fontweight="bold", fontsize=9)
        if loss_pct[i] >= 8:
            ax.text(left_loss[i] + loss_pct[i] / 2, i, f"{loss_pct[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    fig.tight_layout()
    out = CHARTS_DIR / "03_win_tie_loss.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------
# CHART 4: OPERATIONAL TRADEOFF (LATENCY & TOKENS)
# ------------------------------------------------------------
def plot_operational_tradeoff(ops: dict) -> Path:
    lat = ops["latency_sec"]
    tok = ops["tokens"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel A: Latency Breakdown
    systems = ["Base LLM", "RAG LLM"]
    base_val = lat.get("base_mean") or 0
    rag_ret = lat.get("rag_retrieval_mean") or 0
    rag_gen = lat.get("rag_generation_mean") or 0

    ax1.bar(0, base_val, width=0.45, color=BASE_COLOR, label="Base Generation")
    ax1.bar(1, rag_ret, width=0.45, color="#F59E0B", label="RAG Retrieval (ChromaDB)")
    ax1.bar(1, rag_gen, bottom=rag_ret, width=0.45, color=RAG_COLOR, label="RAG Generation")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(systems)
    ax1.set_ylabel("Mean Latency (seconds)")
    ax1.set_title("Mean Latency per Query", fontweight="bold", pad=12)
    ax1.legend()
    ax1.text(0, base_val + 0.05, f"{base_val:.2f}s", ha="center", fontweight="bold")
    ax1.text(1, rag_ret + rag_gen + 0.05, f"{rag_ret + rag_gen:.2f}s", ha="center", fontweight="bold")

    # Panel B: Token Usage
    x = np.arange(2)
    width = 0.34
    in_vals = [tok.get("base_prompt_mean") or 0, tok.get("rag_prompt_mean") or 0]
    out_vals = [tok.get("base_completion_mean") or 0, tok.get("rag_completion_mean") or 0]

    b_in = ax2.bar(x - width / 2, in_vals, width, label="Avg Input Tokens", color=RAG_COLOR)
    b_out = ax2.bar(x + width / 2, out_vals, width, label="Avg Output Tokens", color="#10B981")
    ax2.set_xticks(x)
    ax2.set_xticklabels(systems)
    ax2.set_ylabel("Tokens per Query")
    ax2.set_title(f"Token Usage (RAG Input = {tok.get('prompt_token_multiplier', 0)}x Base)", fontweight="bold", pad=12)
    ax2.legend()
    ax2.bar_label(b_in, fmt="%.0f", padding=3, fontsize=9)
    ax2.bar_label(b_out, fmt="%.0f", padding=3, fontsize=9)

    fig.tight_layout()
    out = CHARTS_DIR / "04_operational_tradeoff.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------
# HTML REPORT BUILDER
# ------------------------------------------------------------
def build_html_report(data: dict, chart_paths: dict[str, Path]) -> None:
    overall = data["overall_paired"]
    ops = data["operational"]
    failures = data["flagged_failure_cases"][:8]

    overall_rows = ""
    for metric, st in overall.items():
        sig_badge = '<span class="badge yes">YES</span>' if st["significant_95"] else '<span class="badge no">No</span>'
        overall_rows += f"""
        <tr>
            <td><strong>{pretty_label(metric)}</strong></td>
            <td>{st['base_mean']:.3f}</td>
            <td>{st['rag_mean']:.3f}</td>
            <td><strong>{st['mean_diff']:+.3f}</strong></td>
            <td>[{st['ci_95_low']:+.3f}, {st['ci_95_high']:+.3f}]</td>
            <td>{st['rag_wins']} / {st['ties']} / {st['rag_losses']}</td>
            <td>{sig_badge}</td>
        </tr>"""

    failure_rows = ""
    for f in failures:
        failure_rows += f"""
        <tr>
            <td><strong>{html.escape(str(f['id']))}</strong><br><small>{html.escape(str(f['category']))}</small></td>
            <td>{html.escape(str(f['question']))}</td>
            <td>Base: {f['base_factual']} &rarr; RAG: {f['rag_factual']} (<strong>{f['diff_factual']:+d}</strong>)</td>
            <td>{f['min_retrieval_distance']}</td>
            <td>{html.escape(str(f['judge_reasoning']))}</td>
        </tr>"""

    fc = overall["factual_correctness"]
    lat = ops["latency_sec"]
    tok = ops["tokens"]

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Base LLM vs. RAG Evaluation Visual Report</title>
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1E293B; background: #F8FAFC; margin: 0; padding: 32px; line-height: 1.5; }}
    .container {{ max-width: 1050px; margin: 0 auto; background: #FFFFFF; padding: 40px; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.06); }}
    h1 {{ margin-top: 0; font-size: 26px; color: #0F172A; }}
    h2 {{ margin-top: 34px; font-size: 19px; color: #0F172A; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; }}
    .subtitle {{ color: #64748B; margin-top: -6px; margin-bottom: 24px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 20px 0 28px; }}
    .kpi {{ background: #F1F5F9; padding: 16px; border-radius: 10px; border-left: 4px solid #2563EB; }}
    .kpi-label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; }}
    .kpi-val {{ font-size: 22px; font-weight: 700; color: #0F172A; margin-top: 4px; }}
    .chart {{ text-align: center; margin: 20px 0; }}
    .chart img {{ max-width: 100%; height: auto; border: 1px solid #E2E8F0; border-radius: 8px; padding: 8px; background: #FFF; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 13.5px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #E2E8F0; text-align: left; vertical-align: top; }}
    th {{ background: #0F172A; color: #FFFFFF; font-weight: 600; }}
    tr:nth-child(even) {{ background: #F8FAFC; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .badge.yes {{ background: #DCFCE7; color: #166534; }}
    .badge.no {{ background: #F1F5F9; color: #475569; }}
    @media print {{
        body {{ background: #FFF; padding: 0; }}
        .container {{ box-shadow: none; padding: 12px; }}
        h2 {{ page-break-after: avoid; }}
        .chart, table {{ page-break-inside: avoid; }}
    }}
</style>
</head>
<body>
<div class="container">
    <h1>Comparative Performance Analysis: Base LLM vs. RAG-Augmented Chatbot</h1>
    <p class="subtitle">Paired Statistical &amp; Operational Evaluation Report &bull; N = {data['total_questions']} Benchmark Questions</p>

    <div class="kpi-grid">
        <div class="kpi">
            <div class="kpi-label">Factual Correctness (&Delta;)</div>
            <div class="kpi-val">{fc['mean_diff']:+.2f} / 5</div>
        </div>
        <div class="kpi">
            <div class="kpi-label">RAG Win Rate (Factual)</div>
            <div class="kpi-val">{fc['rag_wins']}/{fc['n']} ({fc['rag_wins']/fc['n']*100:.0f}%)</div>
        </div>
        <div class="kpi">
            <div class="kpi-label">Mean Latency (Base &rarr; RAG)</div>
            <div class="kpi-val">{lat['base_mean']:.2f}s &rarr; {lat['rag_total_mean']:.2f}s</div>
        </div>
        <div class="kpi">
            <div class="kpi-label">Input Token Overhead</div>
            <div class="kpi-val">{tok['prompt_token_multiplier']}x Base</div>
        </div>
    </div>

    <h2>1. Overall Accuracy Comparison</h2>
    <div class="chart"><img src="data:image/png;base64,{img_to_base64(chart_paths['overall'])}" alt="Overall Accuracy"></div>
    <table>
        <thead>
            <tr><th>Metric</th><th>Base Mean</th><th>RAG Mean</th><th>Mean Diff</th><th>95% CI</th><th>RAG W / T / L</th><th>Sig (95%)</th></tr>
        </thead>
        <tbody>{overall_rows}</tbody>
    </table>

    <h2>2. Category-by-Category Gain (RAG &minus; Base)</h2>
    <div class="chart"><img src="data:image/png;base64,{img_to_base64(chart_paths['category'])}" alt="Category Breakdown"></div>

    <h2>3. Query-by-Query Win / Tie / Loss Distribution</h2>
    <div class="chart"><img src="data:image/png;base64,{img_to_base64(chart_paths['wtl'])}" alt="Win Tie Loss"></div>

    <h2>4. Operational Tradeoff: Latency &amp; Token Consumption</h2>
    <div class="chart"><img src="data:image/png;base64,{img_to_base64(chart_paths['ops'])}" alt="Operational Tradeoff"></div>

    <h2>5. Top Flagged Failure Cases (Qualitative Audit)</h2>
    <table>
        <thead>
            <tr><th>ID / Category</th><th>Question</th><th>Factual Score</th><th>Min Dist</th><th>Judge Reasoning</th></tr>
        </thead>
        <tbody>{failure_rows or '<tr><td colspan="5">No failure cases flagged.</td></tr>'}</tbody>
    </table>
</div>
</body>
</html>
"""
    REPORT_HTML_PATH.write_text(html_doc, encoding="utf-8")


def main():
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Missing {SUMMARY_PATH}. Run 04_Evaluation/analyze_results.py first."
        )

    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    chart_paths = {
        "overall": plot_overall_accuracy(data["overall_paired"]),
        "category": plot_category_breakdown(data["by_category"]),
        "wtl": plot_win_tie_loss(data["overall_paired"]),
        "ops": plot_operational_tradeoff(data["operational"]),
    }

    build_html_report(data, chart_paths)

    print("Visual report generated successfully!")
    print(f"  Charts folder: {CHARTS_DIR}")
    print(f"  HTML report:   {REPORT_HTML_PATH}")


if __name__ == "__main__":
    main()