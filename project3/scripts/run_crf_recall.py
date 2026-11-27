"""Apply experimental OUTSIDE penalty to a saved CRF and raw corpus JSONL."""
import argparse
import json
from pathlib import Path

from project2_from_project1.src.entity_recognition import RawDocument, SemiMarkovCRF
from project2_from_project1.src.run_manifest import sha256_file
from project2_from_project1.src.supervised_contracts import write_contract_jsonl
from project3.src.crf_recall import predict_with_outside_penalty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "corpus", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--document-ids", nargs="+")
    parser.add_argument("--outside-penalty", required=True, type=float)
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output directory must be empty")
    inputs = {name: sha256_file(getattr(args, name)) for name in ("model", "corpus")}
    model = SemiMarkovCRF.from_dict(json.loads(Path(args.model).read_text(encoding="utf-8")))
    documents = [RawDocument(row["document_id"], row["text"]) for row in
                 (json.loads(line) for line in Path(args.corpus).read_text(encoding="utf-8").splitlines())]
    if len({item.document_id for item in documents}) != len(documents):
        raise ValueError("duplicate corpus document ID")
    if args.document_ids is not None:
        selected = set(args.document_ids)
        if not selected <= {item.document_id for item in documents}:
            raise ValueError("unknown document ID")
        documents = [item for item in documents if item.document_id in selected]
    predictions = predict_with_outside_penalty(model, documents, args.outside_penalty)
    if inputs != {name: sha256_file(getattr(args, name)) for name in inputs}:
        raise ValueError("input changed during inference")
    output.mkdir(parents=True, exist_ok=True)
    write_contract_jsonl(predictions, output / "predictions.jsonl")
    manifest = {"schema_version": 1, "experimental": True, "outside_penalty": args.outside_penalty,
                "marginals": "uncalibrated original model posterior, not adjusted decoding distribution",
                "input_sha256": inputs, "document_ids": sorted(item.document_id for item in documents),
                "predictions_sha256": sha256_file(output / "predictions.jsonl")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
