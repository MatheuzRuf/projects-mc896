import json
import numpy as np
import pytest

from project3.src.article_search import load_articles, rank_articles, search_pubmed


def test_pubmed_candidates_are_reranked_locally_without_sending_query():
    calls = []
    def fetch(endpoint, params):
        calls.append((endpoint, params))
        if endpoint == "esearch.fcgi":
            return json.dumps({"esearchresult": {"idlist": ["1", "2"]}}).encode()
        return b"<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>2</PMID><Article><ArticleTitle>Second</ArticleTitle><Abstract><AbstractText>beta</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle><PubmedArticle><MedlineCitation><PMID>1</PMID><Article><ArticleTitle>First</ArticleTitle><Abstract><AbstractText>alpha</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
    class Encoder:
        def encode(self, document):
            vector = [1., 0.] if document.text == "private query" or "Second" in document.text else [0., 1.]
            return (np.array([vector]),)
    result = search_pubmed("public terms", "contact@example.org", "private query", Encoder(), fetch)
    assert [item["pmid"] for item in result] == ["2", "1"]
    assert [item["source_rank"] for item in result] == [2, 1]
    assert result[0]["url"] == "https://pubmed.ncbi.nlm.nih.gov/2/"
    assert "private query" not in repr(calls)
    assert all(params["tool"] == "clinical_graph_search" for _, params in calls)


def test_local_catalog_preserves_tie_order_and_omits_abstract(tmp_path):
    path = tmp_path / "articles.jsonl"
    path.write_text('\n'.join(json.dumps(item) for item in [
        {"pmid": "9", "title": "First", "abstract": "secret abstract"},
        {"pmid": "8", "title": "Second"}]), encoding="utf-8")
    class Encoder:
        def encode(self, document):
            return (np.array([[1., 2.], [1., 2.]]),)
    results = rank_articles(load_articles(path), "query", Encoder())
    assert [item["pmid"] for item in results] == ["9", "8"]
    assert [item["semantic_rank"] for item in results] == [1, 2]
    assert "abstract" not in repr(results)


def test_rejects_invalid_ids_before_fetching_articles():
    def fetch(endpoint, params):
        assert endpoint == "esearch.fcgi"
        return b'{"esearchresult":{"idlist":["1,2"]}}'
    with pytest.raises(ValueError, match="invalid IDs"):
        search_pubmed("terms", "email", "query", object(), fetch)


def test_rejects_missing_pubmed_article_instead_of_misattributing():
    def fetch(endpoint, params):
        return (b'{"esearchresult":{"idlist":["1"]}}' if endpoint == "esearch.fcgi"
                else b'<PubmedArticleSet/>')
    with pytest.raises(ValueError, match="every requested PMID"):
        search_pubmed("terms", "email", "query", object(), fetch)


def test_empty_query_never_requests_pubmed():
    def fetch(endpoint, params):
        pytest.fail("empty query must not access the network")
    with pytest.raises(ValueError, match="query text"):
        search_pubmed("terms", "email", "  ", object(), fetch)


def test_book_article_is_reported_as_unsupported():
    def fetch(endpoint, params):
        return (b'{"esearchresult":{"idlist":["1"]}}' if endpoint == "esearch.fcgi"
                else b'<PubmedArticleSet><PubmedBookArticle/></PubmedArticleSet>')
    with pytest.raises(ValueError, match="book article"):
        search_pubmed("terms", "email", "query", object(), fetch)


def test_offline_cli_outputs_ranks_without_query_or_abstract(tmp_path, monkeypatch, capsys):
    import sys
    from project3.scripts import search_articles

    catalog = tmp_path / "articles.jsonl"
    catalog.write_text(json.dumps({"pmid": "123", "title": "Synthetic title", "abstract": "hidden abstract"}), encoding="utf-8")
    query = tmp_path / "query.txt"
    query.write_text("private query", encoding="utf-8")
    class Encoder:
        def __init__(self, checkpoint):
            pass
        def encode(self, document):
            return (np.array([[1., 0.]]),)
    monkeypatch.setattr(search_articles, "BiomedBertEncoder", Encoder)
    monkeypatch.setattr(sys, "argv", ["search_articles", "--articles", str(catalog),
                                     "--query-text-file", str(query), "--checkpoint", "local"])
    search_articles.main()
    output = capsys.readouterr().out
    assert json.loads(output)["results"][0]["semantic_rank"] == 1
    assert "private query" not in output and "hidden abstract" not in output
