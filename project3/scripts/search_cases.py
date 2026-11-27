"""Search local graph cases by ID, graph, or raw text using saved CRF."""
import argparse
import json
from pathlib import Path

from project2_from_project1.src.clinical_documents import ClinicalDocument
from project2_from_project1.src.entity_recognition import SemiMarkovCRF
from project2_from_project1.src.relation_evaluation import load_supervised_candidates
from project2_from_project1.src.relation_factorial import KNN_MAXIMUM_NGRAM_ORDER, KNN_N_NEIGHBORS
from project2_from_project1.src.run_manifest import sha256_file
from project2_from_project1.src.supervised_contracts import load_contract_jsonl
from project3.src.case_search import CaseSearch, graph_from_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, nargs="+")
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--case-id")
    query.add_argument("--query-graph")
    query.add_argument("--query-text-file")
    parser.add_argument("--model")
    parser.add_argument("--training-corpus")
    parser.add_argument("--training-candidates")
    parser.add_argument("--query-id", default="query")
    parser.add_argument("--metadata", help="JSON object mapping document IDs to article metadata")
    parser.add_argument("--neighbors", type=int, default=KNN_N_NEIGHBORS)
    parser.add_argument("--ngram-order", type=int, default=KNN_MAXIMUM_NGRAM_ORDER)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--entity-only", action="store_true")
    parser.add_argument("--edge-weight", type=float, default=1.0)
    args = parser.parse_args()
    paths = list(args.index)
    if args.query_text_file:
        if not all((args.model, args.training_corpus, args.training_candidates)):
            parser.error("text query requires --model, --training-corpus and --training-candidates")
        paths += [args.query_text_file, args.model, args.training_corpus, args.training_candidates]
    elif args.query_graph:
        paths.append(args.query_graph)
    if args.metadata:
        paths.append(args.metadata)
    hashes = {path: sha256_file(path) for path in paths}
    records = [item for path in args.index for item in load_contract_jsonl(path, "graph")]
    search = CaseSearch(records, include_relations=not args.entity_only, edge_weight=args.edge_weight)
    if args.case_id:
        result = search.search_case(args.case_id, limit=args.limit)
        query_type = "case_id"
    else:
        if args.query_graph:
            graph = load_contract_jsonl(args.query_graph, "graph")
            query_type = "graph"
        else:
            model = SemiMarkovCRF.from_dict(json.loads(Path(args.model).read_text(encoding="utf-8")))
            corpus = [ClinicalDocument.from_dict(json.loads(line)) for line in
                      Path(args.training_corpus).read_text(encoding="utf-8").splitlines()]
            graph = graph_from_text(Path(args.query_text_file).read_text(encoding="utf-8"), args.query_id, model,
                                    corpus, load_supervised_candidates(args.training_candidates),
                                    n_neighbors=args.neighbors, maximum_ngram_order=args.ngram_order)
            query_type = "text_crf_ngram_knn"
        result = search.search_graph(graph, limit=args.limit)
    if args.metadata:
        metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("metadata must map IDs to article metadata")
        for item in result:
            item["metadata"] = metadata.get(item["document_id"])
    if hashes != {path: sha256_file(path) for path in paths}:
        raise ValueError("input changed during search")
    print(json.dumps({"query_type": query_type, "input_sha256": hashes,
                      "configuration": {"include_relations": not args.entity_only, "edge_weight": args.edge_weight,
                                        "neighbors": args.neighbors, "ngram_order": args.ngram_order},
                      "results": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
