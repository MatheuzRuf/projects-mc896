"""PubMed candidate retrieval and local semantic ranking.

The query text is used only for local encoding. Scores are baseline cosine
similarities, not relevance probabilities; BiomedBERT was not trained to rank.
"""
import json
import threading
import time
from urllib.parse import urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import numpy as np
from project2_from_project1.src.entity_recognition import RawDocument

_LOCK = threading.Lock()
_LAST_REQUEST = 0.0
_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
_MAX_RESPONSE = 10 * 1024 * 1024


def fetch_ncbi(endpoint, params):
    """Fetch bounded responses at no more than three requests/second per process."""
    global _LAST_REQUEST
    if endpoint not in ("esearch.fcgi", "efetch.fcgi"):
        raise ValueError("unsupported NCBI endpoint")
    with _LOCK:
        delay = 1 / 3 - (time.monotonic() - _LAST_REQUEST)
        if delay > 0:
            time.sleep(delay)
        _LAST_REQUEST = time.monotonic()
        with urlopen(_BASE + endpoint + "?" + urlencode(params), timeout=30) as response:
            data = response.read(_MAX_RESPONSE + 1)
    if len(data) > _MAX_RESPONSE:
        raise ValueError("NCBI response exceeds size limit")
    return data


def _validate_articles(records):
    result, seen = [], set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each article must be a JSON object")
        pmid, title, abstract = record.get("pmid"), record.get("title"), record.get("abstract", "")
        if not isinstance(pmid, str) or not pmid.isascii() or not pmid.isdigit() or pmid in seen:
            raise ValueError("article PMID must be a unique numeric string")
        if not isinstance(title, str) or not title.strip() or not isinstance(abstract, str):
            raise ValueError("article requires a nonempty title and a string abstract")
        seen.add(pmid)
        result.append({"pmid": pmid, "title": title, "abstract": abstract})
    return result


def load_articles(path):
    """Read a JSONL catalog in its original ranking order."""
    with open(path, encoding="utf-8") as source:
        return _validate_articles(json.loads(line) for line in source if line.strip())


def rank_articles(records, query_text, encoder):
    records = _validate_articles(records)
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("query text must be nonempty")

    def vector(identifier, text):
        matrices = encoder.encode(RawDocument(identifier, text))
        nonempty = [np.asarray(matrix) for matrix in matrices if len(matrix)]
        if not nonempty:
            raise ValueError("text contains no encodable tokens")
        value = np.concatenate(nonempty, axis=0).mean(axis=0)
        if value.ndim != 1 or not np.isfinite(value).all() or np.linalg.norm(value) == 0:
            raise ValueError("encoder returned an invalid or zero vector")
        return value / np.linalg.norm(value)

    query = vector("article-query", query_text)
    ranked = []
    for position, article in enumerate(records, 1):
        candidate = vector("article-" + article["pmid"], article["title"] + "\n" + article["abstract"])
        score = float(query @ candidate)
        ranked.append({"pmid": article["pmid"], "title": article["title"],
                       "url": "https://pubmed.ncbi.nlm.nih.gov/" + article["pmid"] + "/",
                       "source_rank": position, "semantic_similarity": score})
    ranked.sort(key=lambda item: (-item["semantic_similarity"], item["source_rank"]))
    for position, item in enumerate(ranked, 1):
        item["semantic_rank"] = position
    return ranked


def search_pubmed(terms, email, query_text, encoder, fetch=fetch_ncbi, *, retmax=25):
    if not isinstance(terms, str) or not terms.strip() or not isinstance(email, str) or not email.strip():
        raise ValueError("explicit PubMed terms and contact email are required")
    if type(retmax) is not int or not 1 <= retmax <= 100:
        raise ValueError("retmax must be between 1 and 100")
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("query text must be nonempty")
    data = json.loads(fetch("esearch.fcgi", {"db": "pubmed", "term": terms, "sort": "relevance",
                                                "retmode": "json", "retmax": retmax, "email": email,
                                                "tool": "clinical_graph_search"}))
    ids = data["esearchresult"]["idlist"]
    if not isinstance(ids, list) or len(ids) > retmax or any(
        not isinstance(item, str) or not item.isascii() or not item.isdigit() for item in ids
    ) or len(set(ids)) != len(ids):
        raise ValueError("PubMed returned invalid IDs")
    if not ids:
        return []
    xml = fetch("efetch.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "xml", "email": email,
                                "tool": "clinical_graph_search"})
    root = ET.fromstring(xml)
    if root.find("./PubmedBookArticle") is not None:
        raise ValueError("PubMed returned a book article; this record type is not supported")
    by_id = {}
    for citation in root.findall("./PubmedArticle/MedlineCitation"):
        pmid = citation.findtext("PMID")
        title = citation.find("./Article/ArticleTitle")
        abstract = citation.findall("./Article/Abstract/AbstractText")
        if pmid not in ids or pmid in by_id or title is None:
            raise ValueError("PubMed returned unexpected or incomplete article metadata")
        by_id[pmid] = {"pmid": pmid, "title": "".join(title.itertext()),
                       "abstract": " ".join("".join(part.itertext()) for part in abstract)}
    if set(by_id) != set(ids):
        raise ValueError("PubMed did not return metadata for every requested PMID")
    return rank_articles([by_id[pmid] for pmid in ids], query_text, encoder)
