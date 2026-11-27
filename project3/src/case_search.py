"""Local graph search with a shared fitted vocabulary."""
import json

from project2_from_project1.src.clinical_documents import ClinicalDocument
from project2_from_project1.src.entity_recognition import RawDocument
from project2_from_project1.src.ngrams.pipeline import train_and_predict_ngram_knn
from project2_from_project1.src.relation_candidates import generate_candidates
from project2_from_project1.src.relation_factorial import KNN_MAXIMUM_NGRAM_ORDER, KNN_N_NEIGHBORS
from project2_from_project1.src.supervised_graph import build_predicted_graph
from project3.src.graph_embedding import GraphEmbedder


class CaseSearch:
    def __init__(self, records, **options):
        records = tuple(records)
        self.embedder = GraphEmbedder.fit(records, **options)
        self.ids, self.matrix = self.embedder.transform(records)
        self.features = self.embedder.vectorizer.get_feature_names_out()

    def _search(self, row, excluded, limit):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        scores = (self.matrix @ row.T).toarray().ravel()
        results = []
        for index, score in enumerate(scores):
            if score <= 0 or self.ids[index] in excluded:
                continue
            overlap = self.matrix.getrow(index).multiply(row).tocoo()
            evidence = sorted(((float(value), self.features[column]) for column, value in zip(overlap.col, overlap.data)),
                              key=lambda item: (-item[0], item[1]))
            results.append({"document_id": self.ids[index], "score": float(score),
                            "evidence": [{"feature": json.loads(feature), "contribution": value}
                                         for value, feature in evidence[:10]]})
        return sorted(results, key=lambda item: (-item["score"], item["document_id"]))[:limit]

    def search_case(self, document_id, *, limit=10):
        if document_id not in self.ids:
            raise ValueError("unknown index document ID")
        return self._search(self.matrix.getrow(self.ids.index(document_id)), {document_id}, limit)

    def search_graph(self, records, *, limit=10, exclude_ids=()):
        ids, matrix = self.embedder.transform(records)
        if len(ids) != 1:
            raise ValueError("query graph must contain exactly one document")
        return self._search(matrix.getrow(0), set(exclude_ids) | set(ids), limit)


def graph_from_text(text, document_id, model, training_documents, training_candidates, *, n_neighbors=KNN_N_NEIGHBORS,
                    maximum_ngram_order=KNN_MAXIMUM_NGRAM_ORDER):
    """Build a query using a saved CRF and the same gold-trained relation k-NN setup."""
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, int) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer")
    if isinstance(maximum_ngram_order, bool) or not isinstance(maximum_ngram_order, int) or maximum_ngram_order not in (1, 2, 3):
        raise ValueError("maximum_ngram_order must be 1, 2, or 3")
    training_candidates = tuple(training_candidates)
    if not training_candidates:
        raise ValueError("training candidates cannot be empty")
    training_ids = {item.document_id for item in training_candidates}
    corpus = list(training_documents)
    corpus_ids = [item.document_id for item in corpus]
    if len(set(corpus_ids)) != len(corpus_ids) or not training_ids <= set(corpus_ids):
        raise ValueError("corpus must contain each training document exactly once")
    training_documents = [item for item in corpus if item.document_id in training_ids]
    if document_id in training_ids:
        raise ValueError("query ID overlaps relation training corpus")
    raw = RawDocument(document_id, text)
    entities = model.predict([raw])
    candidates = generate_candidates([raw], entities)
    query = ClinicalDocument(document_id, text, [], [], [], [])
    if candidates:
        relations = train_and_predict_ngram_knn([*training_documents, query], training_candidates, candidates,
                                                n_neighbors=n_neighbors, maximum_ngram_order=maximum_ngram_order,
                                                entity_predictions=entities).predictions
    else:
        relations = ()
    return build_predicted_graph({document_id: text}, [document_id], entities, relations)
