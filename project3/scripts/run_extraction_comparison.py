"""Compare CRF and local BiomedBERT on frozen development folds."""
import argparse
import json

from project3.src.extraction_study import run_extraction_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "projection", "projection-manifest", "frozen-dataset", "crf-entity-study", "checkpoint", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--folds", nargs="+", type=int)
    args = parser.parse_args()
    result = run_extraction_comparison(args.corpus, args.projection, args.projection_manifest, args.frozen_dataset,
                                       args.crf_entity_study, args.checkpoint, args.output_dir, folds=args.folds)
    print(json.dumps({"folds": [row["fold"] for row in result["folds"]], "manifest": args.output_dir + "/manifest.json"}))


if __name__ == "__main__":
    main()
