"""Render evaluation results as `results/RESULTS.md` plus two PNG charts.

Chart colours follow a fixed categorical order validated for colour-vision deficiency
(blue, orange, aqua). Every chart sits next to a table with the exact values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .ingestion import load_documents

SLOT = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
MODE_COLOR = {"dense": SLOT[0], "sparse": SLOT[1], "hybrid": SLOT[2]}
MODE_LABEL = {"dense": "Dense", "sparse": "BM25 (sparse)", "hybrid": "Hybrid (dense + BM25, RRF)"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _short(model: str) -> str:
    return model.split("/")[-1]


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_retrieval(results: dict[str, Any], path: Path, default_model: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    groups: list[tuple[str, list[dict[str, Any]], bool]] = []
    first = results["models"][0]
    sparse = [r for r in first["retrieval"] if r["mode"] == "sparse"]
    if sparse:
        groups.append(("BM25 only (no embeddings)", sparse, False))
    for m in results["models"]:
        rows = [r for r in m["retrieval"] if r["mode"] != "sparse"]
        groups.append((f"{_short(m['model'])} ({m['dim']}-d)", rows, m["model"] == default_model))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.62 * len(groups) + 1.9), sharey=True)
    bar_h = 0.34
    for ax, metric, title in zip(axes, ("hit@1", "mrr@10"), ("Hit@1", "MRR@10"), strict=True):
        _style(ax)
        for gi, (_, rows, is_default) in enumerate(groups):
            offsets = [0.0] if len(rows) == 1 else [-bar_h / 2, bar_h / 2]
            for row, off in zip(rows, offsets, strict=True):
                y = gi + off
                ax.barh(
                    y,
                    row[metric],
                    height=bar_h,
                    color=MODE_COLOR[row["mode"]],
                    edgecolor="white",
                    linewidth=2,
                )
                if is_default and row["mode"] == "hybrid":
                    ax.text(
                        row[metric] + 0.015,
                        y,
                        f"{row[metric]:.3f}",
                        va="center",
                        ha="left",
                        fontsize=8.5,
                        color=TEXT,
                    )
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    axes[0].set_yticks(range(len(groups)))
    axes[0].set_yticklabels([g[0] for g in groups], color=TEXT, fontsize=9)
    axes[0].invert_yaxis()
    handles = [
        Patch(color=MODE_COLOR[m], label=MODE_LABEL[m]) for m in ("dense", "sparse", "hybrid")
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.945),
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )
    n = results["dataset"]["in_domain_queries"]
    fig.suptitle(
        f"Retrieval quality on {n} paraphrased questions (value shown for the default "
        "configuration)",
        x=0.01,
        y=0.99,
        ha="left",
        color=TEXT,
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _plot_routing(model_result: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    routing = model_result["routing"]
    threshold = routing["threshold"]
    in_conf = routing["confidence_in_domain"]
    out = list(
        zip(routing["confidence_out_of_domain"], routing["out_of_domain_categories"], strict=True)
    )
    groups = [
        ("In-domain (ML FAQ)", in_conf),
        ("Out-of-domain: general", [c for c, cat in out if cat == "general"]),
        ("Out-of-domain: ML-adjacent", [c for c, cat in out if cat == "near_domain"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    rng = np.random.default_rng(0)
    _style(ax1)
    for i, (_, values) in enumerate(groups):
        jitter = rng.uniform(-0.18, 0.18, size=len(values))
        ax1.scatter(
            values,
            np.full(len(values), i) + jitter,
            s=34,
            color=SLOT[i],
            edgecolors="white",
            linewidths=0.9,
            zorder=3,
        )
    ax1.axvline(threshold, color=TEXT_2, linestyle="--", linewidth=1.2, zorder=2)
    ax1.text(
        threshold + 0.005,
        -0.55,
        f"threshold {threshold:.2f}",
        color=TEXT_2,
        fontsize=8.5,
        va="bottom",
    )
    ax1.set_yticks(range(len(groups)))
    ax1.set_yticklabels([f"{name} (n={len(v)})" for name, v in groups], color=TEXT, fontsize=9)
    ax1.set_ylim(len(groups) - 0.5, -0.75)
    ax1.set_xlabel("Best knowledge-base cosine similarity", color=TEXT_2, fontsize=9)
    ax1.set_title(
        "Confidence separates covered from uncovered questions",
        loc="left",
        color=TEXT,
        fontsize=10.5,
    )

    _style(ax2)
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    xs = [r["threshold"] for r in routing["dev_sweep"]]
    ys = [r["balanced_accuracy"] for r in routing["dev_sweep"]]
    ax2.plot(xs, ys, color=SLOT[0], linewidth=2)
    best = next(r for r in routing["dev_sweep"] if r["threshold"] == threshold)
    ax2.scatter(
        [threshold],
        [best["balanced_accuracy"]],
        s=46,
        color=SLOT[0],
        edgecolors="white",
        linewidths=1.2,
        zorder=3,
    )
    ax2.annotate(
        f"{threshold:.2f} → {best['balanced_accuracy']:.2f}",
        (threshold, best["balanced_accuracy"]),
        xytext=(threshold - 0.035, best["balanced_accuracy"] - 0.13),
        textcoords="data",
        fontsize=8.5,
        color=TEXT,
        ha="center",
    )
    ax2.set_ylim(0.4, 1.02)
    ax2.set_xlabel("Threshold", color=TEXT_2, fontsize=9)
    ax2.set_title("Balanced routing accuracy (dev split)", loc="left", color=TEXT, fontsize=10.5)

    fig.suptitle(
        f"Routing with {_short(model_result['model'])}",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------


def write_report(results: dict[str, Any], output_dir: Path, default_model: str) -> None:
    models = results["models"]
    default = next((m for m in models if m["model"] == default_model), models[0])
    titles = {d.id: d.title for d in load_documents([PROJECT_ROOT / "data" / "knowledge_base"])}
    env, data = results["environment"], results["dataset"]

    charts = True
    try:
        _plot_retrieval(results, output_dir / "retrieval_quality.png", default["model"])
        _plot_routing(default, output_dir / "routing.png")
    except ImportError:
        charts = False

    lines = [
        "# Results",
        "",
        f"Generated by `agentic-rag eval` on {results['generated_at']} "
        f"({env['platform']}, Python {env['python']}, CPU only). Raw numbers are in "
        "[`metrics.json`](metrics.json).",
        "",
        "## Setup",
        "",
        f"- **Knowledge base:** {data['knowledge_base_documents']} machine-learning FAQ entries "
        "([`data/knowledge_base/ml_faq.md`](../data/knowledge_base/ml_faq.md)).",
        f"- **In-domain questions:** {data['in_domain_queries']} paraphrased questions, each "
        "labelled with the entry that answers it "
        "([`data/eval/in_domain.jsonl`](../data/eval/in_domain.jsonl)).",
        f"- **Out-of-domain questions:** {data['out_of_domain_queries']} "
        f"({data['out_of_domain_general']} general-knowledge, "
        f"{data['out_of_domain_near_domain']} ML-adjacent topics the knowledge base does not "
        "cover, e.g. CUDA errors or pandas syntax) "
        "([`data/eval/out_of_domain.jsonl`](../data/eval/out_of_domain.jsonl)).",
        "- In-memory Qdrant; FastEmbed ONNX models; the same chunking for every model.",
        "",
        "## 1. Retrieval quality",
        "",
        "Hit@k: share of questions whose labelled entry is in the top k. MRR@10: mean "
        "reciprocal rank of that entry. Latency is warm, per query, and includes the extra "
        "dense search used for the routing confidence.",
        "",
        "| Embedding model | Mode | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 latency |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        for r in m["retrieval"]:
            model_cell = "n/a (lexical)" if r["mode"] == "sparse" else f"`{_short(m['model'])}`"
            bold = "**" if (m is default and r["mode"] == "hybrid") else ""
            lines.append(
                f"| {bold}{model_cell}{bold} | {bold}{MODE_LABEL[r['mode']]}{bold} | "
                f"{_pct(r['hit@1'])} | {_pct(r['hit@3'])} | {_pct(r['hit@5'])} | "
                f"{r['mrr@10']:.3f} | {r['latency_p50_ms']:.1f} ms |"
            )
    lines += ["", "Bold: the default configuration.", ""]
    if charts:
        lines += ["![Retrieval quality](retrieval_quality.png)", ""]

    lines += [
        "## 2. Routing: knowledge base or web?",
        "",
        "`smart_search` answers from the knowledge base when the best cosine similarity is at "
        "or above a threshold, and from the web otherwise. Questions are split into interleaved "
        "dev/test halves: the threshold is picked on dev (best balanced accuracy) and the table "
        "reports the held-out **test** half.",
        "",
        "| Embedding model | Threshold (from dev) | KB recall (in-domain → KB) | Web recall: "
        "general | Web recall: ML-adjacent | Balanced accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        t = m["routing"]["test"]
        lines.append(
            f"| `{_short(m['model'])}` | {m['routing']['threshold']:.2f} | {_pct(t['kb_recall'])} "
            f"| {_pct(t['web_recall_general'])} | {_pct(t['web_recall_near_domain'])} "
            f"| {_pct(t['balanced_accuracy'])} |"
        )
    lines += [""]
    if charts:
        lines += ["![Routing](routing.png)", ""]

    rc = results["reload_cost"]
    lines += [
        "## 3. Loading the embedding model once",
        "",
        "The original prototype built a new embedding model inside every tool call. Median "
        f"time to embed one query with `{_short(rc['model'])}`:",
        "",
        "| Model lifecycle | Median per query |",
        "|---|---:|",
        f"| Built on every call (original design) | {rc['reload_per_call_ms']:.0f} ms |",
        f"| Loaded once per process (this project) | {rc['loaded_once_ms']:.1f} ms |",
        "",
        f"About **{rc['speedup']:.0f}x** less embedding time per query. Model files were "
        "already in the local cache, so this understates the cost of a true cold start.",
        "",
        f"## 4. Error analysis: Hit@1 misses (`{_short(default['model'])}`, hybrid)",
        "",
        "| Question | Expected entry | Ranked first instead |",
        "|---|---|---|",
    ]
    hybrid = next(r for r in default["retrieval"] if r["mode"] == "hybrid")
    for miss in hybrid["misses_at_1"]:
        got = miss["got"][0] if miss["got"] else None
        lines.append(
            f"| {miss['query']} | {titles.get(miss['expected'], miss['expected'])} | "
            f"{titles.get(got, got) if got else '(nothing)'} |"
        )
    if not hybrid["misses_at_1"]:
        lines.append("| (none) | | |")

    lines += [
        "",
        "## Caveats",
        "",
        "- The evaluation set is small and hand-written by the author of the knowledge base, "
        "so absolute numbers are optimistic. Compare configurations with each other rather "
        "than reading the numbers as general benchmarks.",
        "- With a test half of about 46 questions, one routing mistake moves a recall figure "
        "by several points.",
        "- The routing threshold depends on the embedding model: re-run `agentic-rag eval` "
        "and update `RELEVANCE_THRESHOLD` when you change `DENSE_MODEL` or the knowledge base.",
        "- Latency was measured on one machine; expect different absolute values elsewhere.",
        "",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
