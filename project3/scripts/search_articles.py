"""Rank PubMed candidates or a local JSONL catalog with local BiomedBERT.

JSONL records require string fields pmid and title, and optional abstract.
Run: python -m project3.scripts.search_articles --help
"""
import argparse
import json
from pathlib import Path

from project3.src.article_search import load_articles, rank_articles, search_pubmed
from project3.src.biomedbert_encoder import BiomedBertEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pubmed-terms", help="Explicit public search terms sent to PubMed")
    source.add_argument("--articles", help="Local JSONL catalog in source ranking order")
    parser.add_argument("--email", help="NCBI contact email; required for PubMed")
    parser.add_argument("--query-text-file", required=True, help="Local semantic query, never sent to PubMed")
    parser.add_argument("--checkpoint", required=True, help="Local BiomedBERT checkpoint directory")
    parser.add_argument("--retmax", type=int, default=25, help="Maximum PubMed candidates (1–100)")
    args = parser.parse_args()
    if args.pubmed_terms is not None and not (args.email and args.email.strip()):
        parser.error("--email is required with --pubmed-terms")
    if not 1 <= args.retmax <= 100:
        parser.error("--retmax must be between 1 and 100")
    query = Path(args.query_text_file).read_text(encoding="utf-8")
    encoder = BiomedBertEncoder(args.checkpoint)
    if args.articles is not None:
        results = rank_articles(load_articles(args.articles), query, encoder)
        source_name = "local_catalog"
    else:
        results = search_pubmed(args.pubmed_terms, args.email, query, encoder, retmax=args.retmax)
        source_name = "pubmed_relevance"
    print(json.dumps({"source": source_name,
                      "score_description": "Baseline cosine similarity; BiomedBERT is not trained for ranking.",
                      "results": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
