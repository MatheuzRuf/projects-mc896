"""Generate static Project 3 visualizations from saved shared artifacts."""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def _metrics_chart(metrics, output):
    rows = metrics["extraction_development_metrics"]
    categories = ("entities", "relations", "concept_nodes", "concept_edges")
    versions = ("A", "B")
    averages = {}
    for version in versions:
        averages[version] = {}
        for category in categories:
            values = [
                row[category]
                for fold, row in rows.items()
                if fold.endswith("/" + version)
            ]
            averages[version][category] = {
                measure: sum(value[measure] for value in values) / len(values)
                for measure in ("precision", "recall", "f1")
            }

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    labels = [category.replace("_", "\n") for category in categories]
    x = range(len(categories))
    for axis, measure in zip(axes, ("precision", "recall", "f1"), strict=True):
        a = [averages["A"][category][measure] for category in categories]
        b = [averages["B"][category][measure] for category in categories]
        width = 0.36
        axis.bar([position - width / 2 for position in x], a, width, label="CRF", color="#4C78A8")
        axis.bar([position + width / 2 for position in x], b, width, label="BiomedBERT", color="#F58518")
        axis.set_title(measure.upper())
        axis.set_xticks(list(x), labels)
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.suptitle("Project 3 - Development Metrics (mean across folds)")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return averages


def _case_graph(annotation, output):
    graph = nx.DiGraph()
    nodes = {node["id"]: node for node in annotation["nodes"]}
    for node_id, node in nodes.items():
        graph.add_node(node_id, label=node["type"])
    for edge in annotation["edges"]:
        graph.add_edge(edge["source"], edge["target"], relation=edge["relation"])

    fig, axis = plt.subplots(figsize=(15, 10))
    position = nx.spring_layout(graph, seed=42, k=0.7)
    types = sorted({node["type"] for node in nodes.values()})
    colors = plt.cm.tab20(range(len(types)))
    type_color = dict(zip(types, colors, strict=True))
    node_colors = [type_color[nodes[node]["type"]] for node in graph.nodes]
    nx.draw_networkx_nodes(graph, position, node_color=node_colors, node_size=180, alpha=0.92, ax=axis)
    nx.draw_networkx_edges(graph, position, arrows=True, arrowsize=8, width=0.7,
                           alpha=0.45, connectionstyle="arc3,rad=0.08", ax=axis)
    nx.draw_networkx_labels(graph, position, labels={node: str(node) for node in graph.nodes},
                            font_size=6, ax=axis)
    edge_labels = {(edge["source"], edge["target"]): edge["relation"] for edge in annotation["edges"]}
    nx.draw_networkx_edge_labels(graph, position, edge_labels=edge_labels, font_size=4,
                                 rotate=False, alpha=0.7, ax=axis)
    legend = [
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=7,
                   markerfacecolor=type_color[node_type], markeredgecolor="none", label=node_type)
        for node_type in types
    ]
    axis.legend(handles=legend, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.12))
    axis.set_title(f"{annotation['case_id']} - {annotation['article_id']}")
    axis.axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return len(nodes), len(graph.edges)


def _fold_f1_chart(rows, output):
    categories = ("entities", "relations", "concept_nodes", "concept_edges")
    folds = sorted({key.split("/")[0] for key in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    colors = {"entities": "#4C78A8", "relations": "#F58518",
              "concept_nodes": "#54A24B", "concept_edges": "#B279A2"}
    for axis, version in zip(axes, ("A", "B"), strict=True):
        for category in categories:
            values = [rows[f"{fold}/{version}"][category]["f1"] for fold in folds]
            axis.plot(range(1, len(folds) + 1), values, marker="o",
                      linewidth=2, label=category.replace("_", " "), color=colors[category])
        axis.set_xticks(range(1, len(folds) + 1), [fold.replace("fold-", "") for fold in folds])
        axis.set_xlabel("Fold")
        axis.set_title("CRF" if version == "A" else "BiomedBERT")
        axis.set_ylim(0, max(
            rows[f"{fold}/{version}"][category]["f1"]
            for fold in folds for category in categories
        ) * 1.15)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("F1")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("F1 by Development Fold")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _precision_recall_chart(rows, output):
    categories = ("entities", "relations", "concept_nodes", "concept_edges")
    colors = {"A": "#4C78A8", "B": "#F58518"}
    markers = {"entities": "o", "relations": "s", "concept_nodes": "^", "concept_edges": "D"}
    fig, axis = plt.subplots(figsize=(8, 7))
    for version in ("A", "B"):
        for category in categories:
            values = [rows[key] for key in rows if key.endswith("/" + version)]
            precision = [value[category]["precision"] for value in values]
            recall = [value[category]["recall"] for value in values]
            axis.scatter(recall, precision, marker=markers[category], s=75,
                         color=colors[version], alpha=0.65,
                         label=f"{'CRF' if version == 'A' else 'BiomedBERT'} - {category}")
    axis.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
    axis.set_xlim(0, 0.55)
    axis.set_ylim(0, 0.55)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-Recall by Fold and Task")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _aggregate_counts_chart(rows, output):
    categories = ("entities", "relations", "concept_nodes", "concept_edges")
    labels = [category.replace("_", "\n") for category in categories]

    def counts(value):
        true_positive = value["true_positive"]
        false_positive = value.get("false_positive", value["predicted"] - true_positive)
        false_negative = value.get("false_negative", value["support"] - true_positive)
        return true_positive, false_positive, false_negative

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, version in zip(axes, ("A", "B"), strict=True):
        tp, fp, fn = [], [], []
        for category in categories:
            values = [row[category] for key, row in rows.items() if key.endswith("/" + version)]
            totals = [counts(value) for value in values]
            tp.append(sum(value[0] for value in totals))
            fp.append(sum(value[1] for value in totals))
            fn.append(sum(value[2] for value in totals))
        x = np.arange(len(categories))
        axis.bar(x, tp, label="True positive", color="#54A24B")
        axis.bar(x, fp, bottom=tp, label="False positive", color="#E45756")
        axis.bar(x, fn, bottom=np.add(tp, fp), label="False negative", color="#F2CF5B")
        axis.set_xticks(x, labels)
        axis.set_title("CRF" if version == "A" else "BiomedBERT")
        axis.set_ylabel("Aggregate count")
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.suptitle("Aggregated Error Counts across 5 Folds")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        version: {
            category: {
                "true_positive": sum(counts(row[category])[0] for key, row in rows.items()
                                     if key.endswith("/" + version)),
                "false_positive": sum(counts(row[category])[1] for key, row in rows.items()
                                      if key.endswith("/" + version)),
                "false_negative": sum(counts(row[category])[2] for key, row in rows.items()
                                      if key.endswith("/" + version)),
            }
            for category in categories
        }
        for version in ("A", "B")
    }


def _fold_delta_chart(rows, output):
    categories = ("entities", "relations", "concept_nodes", "concept_edges")
    folds = sorted({key.split("/")[0] for key in rows})
    fig, axis = plt.subplots(figsize=(10, 6))
    x = np.arange(len(folds))
    width = 0.18
    for index, category in enumerate(categories):
        deltas = [
            rows[f"{fold}/B"][category]["f1"] - rows[f"{fold}/A"][category]["f1"]
            for fold in folds
        ]
        axis.plot(x, deltas, marker="o", linewidth=1.5,
                  label=category.replace("_", " "))
    axis.axhline(0, color="#333333", linewidth=1)
    axis.set_xticks(x, [fold.replace("fold-", "") for fold in folds])
    axis.set_xlabel("Fold")
    axis.set_ylabel("BiomedBERT F1 - CRF F1")
    axis.set_title("Paired F1 Difference by Fold")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _node_relation_chart(annotations, output):
    node_counts = Counter(
        node["type"] for annotation in annotations for node in annotation["nodes"]
    )
    relation_counts = Counter(
        edge["relation"] for annotation in annotations for edge in annotation["edges"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    items = sorted(node_counts.items(), key=lambda item: (-item[1], item[0]))
    axes[0].barh([item[0] for item in items], [item[1] for item in items],
                 color="#4C78A8")
    axes[0].invert_yaxis()
    axes[0].set_title("Node Types across Shared Annotations")
    axes[0].set_xlabel("Count")
    axes[0].grid(axis="x", alpha=0.25)
    items = sorted(relation_counts.items(), key=lambda item: (-item[1], item[0]))
    axes[1].barh([item[0] for item in items], [item[1] for item in items],
                 color="#F58518")
    axes[1].invert_yaxis()
    axes[1].set_title("Relations across Shared Annotations")
    axes[1].set_xlabel("Count")
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return dict(sorted(node_counts.items(), key=lambda item: (-item[1], item[0]))), \
        dict(sorted(relation_counts.items(), key=lambda item: (-item[1], item[0])))


def _embedding_chart(metrics, output):
    embedding = metrics["embedding_fold_01"]
    labels = ("A: CRF graph", "B: BiomedBERT graph")
    shapes = [embedding["A"]["shape"], embedding["B"]["shape"]]
    nnz = [embedding["A"]["nnz"], embedding["B"]["nnz"]]
    densities = [value / (shape[0] * shape[1]) for value, shape in zip(nnz, shapes, strict=True)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, nnz, color=["#4C78A8", "#F58518"])
    axes[0].set_ylabel("Non-zero entries")
    axes[0].set_title("Embedding Density")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(labels, densities, color=["#4C78A8", "#F58518"])
    axes[1].set_ylabel("Density")
    axes[1].set_title("Filling Rate")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Shared Graph Embedding Fold 01")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    annotations = [
        json.loads(line)
        for line in Path(args.annotations).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not annotations:
        raise ValueError("annotations JSONL is empty")

    averages = _metrics_chart(metrics, output / "development-metrics.png")
    rows = metrics["extraction_development_metrics"]
    _fold_f1_chart(rows, output / "fold-f1.png")
    _precision_recall_chart(rows, output / "precision-recall.png")
    aggregate_counts = _aggregate_counts_chart(rows, output / "aggregate-error-counts.png")
    _fold_delta_chart(rows, output / "paired-f1-difference.png")
    node_counts, relation_counts = _node_relation_chart(annotations, output / "annotation-distributions.png")
    _embedding_chart(metrics, output / "embedding-density.png")
    nodes, edges = _case_graph(annotations[0], output / "case-graph.png")
    summary = {
        "metrics_chart": "development-metrics.png",
        "case_graph": "case-graph.png",
        "fold_f1_chart": "fold-f1.png",
        "precision_recall_chart": "precision-recall.png",
        "aggregate_error_counts_chart": "aggregate-error-counts.png",
        "paired_f1_difference_chart": "paired-f1-difference.png",
        "annotation_distributions_chart": "annotation-distributions.png",
        "embedding_density_chart": "embedding-density.png",
        "case_id": annotations[0]["case_id"],
        "article_id": annotations[0]["article_id"],
        "annotation_count": len(annotations),
        "graph_nodes": nodes,
        "graph_edges": edges,
        "average_development_metrics": averages,
        "aggregate_error_counts": aggregate_counts,
        "node_type_counts": node_counts,
        "relation_counts": relation_counts,
    }
    (output / "visualization-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
