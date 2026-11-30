from FlagEmbedding import FlagReranker
from qdrant_client import models
from src.config import COLLECTION_NAME, RERANKER_MODEL
from src.ingestion.indexer import client, embed_model

reranker = FlagReranker(RERANKER_MODEL, use_fp16=True)


def retrieve_and_rerank(query: str, company: str | None = None, top_k: int = 5) -> list[dict]:
    encoded = embed_model.encode(query, return_dense=True, return_sparse=True)
    sparse_dict = encoded["lexical_weights"]

    query_filter = None
    if company:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="company", match=models.MatchValue(value=company))]
        )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=encoded["dense_vecs"].tolist(),
                using="dense",
                limit=20,
                filter=query_filter,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=[int(k) for k in sparse_dict.keys()],
                    values=[float(v) for v in sparse_dict.values()],
                ),
                using="sparse",
                limit=20,
                filter=query_filter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=15,
    )

    unique_parents = {}
    for hit in results.points:
        pid = hit.payload["parent_id"]
        if pid not in unique_parents:
            unique_parents[pid] = hit.payload["parent_text"]

    parent_docs = list(unique_parents.values())
    if not parent_docs:
        return []

    pairs = [[query, doc] for doc in parent_docs]
    scores = reranker.compute_score(pairs, normalize=True)
    if isinstance(scores, float):
        scores = [scores]

    ranked = sorted(zip(parent_docs, scores), key=lambda x: x[1], reverse=True)
    return [{"text": doc, "score": float(score)} for doc, score in ranked[:top_k]]