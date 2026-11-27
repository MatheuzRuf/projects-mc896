"""Fit one graph feature vocabulary and transform graph JSONL files."""
import argparse
import hashlib
import json
from pathlib import Path

from scipy.sparse import save_npz

from project2_from_project1.src.supervised_contracts import load_contract_jsonl
from project3.src.graph_embedding import GraphEmbedder


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", nargs="+", required=True)
    parser.add_argument("--graphs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--entity-only", action="store_true")
    parser.add_argument("--edge-weight", type=float, default=1.0)
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output directory must be empty")
    index_paths = [Path(p) for p in args.index]
    graph_paths = [Path(p) for p in args.graphs]
    input_hashes = {str(p): _hash(p) for p in [*index_paths, *graph_paths]}
    index_records = [record for p in index_paths for record in load_contract_jsonl(p, "graph")]
    embedder = GraphEmbedder.fit(index_records, include_relations=not args.entity_only, edge_weight=args.edge_weight)
    output.mkdir(parents=True, exist_ok=True)
    vocabulary = list(embedder.vectorizer.get_feature_names_out())
    _json(output / "vocabulary.json", vocabulary)
    transforms = []
    for number, path in enumerate(graph_paths, 1):
        ids, matrix = embedder.transform(load_contract_jsonl(path, "graph"))
        stem = f"graph-{number:03d}"
        save_npz(output / (stem + ".npz"), matrix)
        _json(output / (stem + "-documents.json"), list(ids))
        transforms.append({"source": str(path), "source_sha256": input_hashes[str(path)],
                           "matrix": stem + ".npz", "documents": stem + "-documents.json",
                           "rows": len(ids), "zero_rows": int((matrix.getnnz(axis=1) == 0).sum()),
                           "matrix_sha256": _hash(output / (stem + ".npz")),
                           "documents_sha256": _hash(output / (stem + "-documents.json"))})
    if any(_hash(Path(path)) != digest for path, digest in input_hashes.items()):
        raise ValueError("input changed during embedding")
    manifest = {"version": 1, "index": [{"path": str(p), "sha256": input_hashes[str(p)]} for p in index_paths],
                "include_relations": embedder.include_relations, "edge_weight": embedder.edge_weight,
                "vocabulary": "vocabulary.json", "vocabulary_sha256": _hash(output / "vocabulary.json"),
                "features": len(vocabulary), "transforms": transforms}
    _json(output / "manifest.json", manifest)
    print(json.dumps({"manifest": str(output / "manifest.json"), "transforms": len(transforms)}))


if __name__ == "__main__":
    main()
