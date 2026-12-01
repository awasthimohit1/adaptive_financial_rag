from functools import lru_cache
from FlagEmbedding import BGEM3FlagModel, FlagReranker
from qdrant_client import QdrantClient, models
from src.config import QDRANT_URL, COLLECTION_NAME, EMBEDDING_MODEL, RERANKER_MODEL

client = QdrantClient(url=QDRANT_URL)
embed_model = BGEM3FlagModel(EMBEDDING_MODEL, use_fp16=False, devices=["cpu"])
reranker = FlagReranker(RERANKER_MODEL, use_fp16=False, devices=["cpu"])


@lru_cache(maxsize=1)
def get_indexed_catalog(collection_name: str = COLLECTION_NAME) -> dict[str, list[int]]:
    """Returns {exact_company_name: [sorted_years]} from Qdrant payloads."""
    catalog: dict[str, set[int]] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=["company", "year"],
            with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            comp = payload.get("company")
            yr = payload.get("year")
            if comp:
                catalog.setdefault(str(comp), set())
                if yr is not None:
                    catalog[str(comp)].add(int(yr))
        if offset is None:
            break
    return {comp: sorted(yrs) for comp, yrs in sorted(catalog.items())}


def resolve_company_and_year(
    company: str | None,
    year: int | str | None,
    collection_name: str = COLLECTION_NAME,
) -> tuple[str | None, int | None, bool]:
    """
    Matches user/LLM company string to exact Qdrant payload value and resolves 'latest'.
    Returns: (matched_company, resolved_year, company_in_corpus)
    """
    catalog = get_indexed_catalog(collection_name)
    if not company:
        resolved_yr = int(year) if isinstance(year, int) or (isinstance(year, str) and year.isdigit()) else None
        return None, resolved_yr, True

    norm = company.strip().lower()
    matched_comp = None
    for indexed_comp in catalog:
        if indexed_comp.lower() == norm or norm in indexed_comp.lower() or indexed_comp.lower() in norm:
            matched_comp = indexed_comp
            break

    if not matched_comp:
        return company, None, False

    available_years = catalog.get(matched_comp, [])
    if year == "latest" and available_years:
        return matched_comp, max(available_years), True
    if isinstance(year, int) or (isinstance(year, str) and year.isdigit()):
        return matched_comp, int(year), True
    return matched_comp, None, True


def retrieve_and_rerank(
    query: str,
    top_k: int = 4,
    score_threshold: float = 0.35,
    company: str | None = None,
    year: int | None = None,
    collection_name: str = COLLECTION_NAME,
) -> list[str]:
    encoded = embed_model.encode(query, return_dense=True, return_sparse=True)
    dense_vec = encoded["dense_vecs"].tolist()
    sparse_dict = encoded["lexical_weights"]
    sparse_vec = models.SparseVector(
        indices=[int(k) for k in sparse_dict.keys()],
        values=[float(v) for v in sparse_dict.values()],
    )

    must_conditions = []
    if company:
        must_conditions.append(
            models.FieldCondition(key="company", match=models.MatchValue(value=company))
        )
    if year is not None:
        must_conditions.append(
            models.FieldCondition(key="year", match=models.MatchValue(value=int(year)))
        )
    query_filter = models.Filter(must=must_conditions) if must_conditions else None

    results = client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(query=dense_vec, using="dense", filter=query_filter, limit=15),
            models.Prefetch(query=sparse_vec, using="sparse", filter=query_filter, limit=15),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=15,
        with_payload=True,
    ).points

    # Deduplicate parent chunks and stamp explicit provenance headers
    seen_parents = set()
    parent_docs = []
    for hit in results:
        payload = hit.payload or {}
        pid = payload.get("parent_id")
        ptext = payload.get("parent_text", "")
        if pid and pid not in seen_parents and ptext:
            seen_parents.add(pid)
            comp_tag = payload.get("company", "Unknown")
            yr_tag = payload.get("year", "Unknown")
            stamped = f"[Company: {comp_tag} | Filing Year: FY{yr_tag}]\n{ptext}"
            parent_docs.append(stamped)

    if not parent_docs:
        return []

    pairs = [[query, doc] for doc in parent_docs]
    scores = reranker.compute_score(pairs, normalize=True)
    if isinstance(scores, float):
        scores = [scores]

    ranked = sorted(zip(parent_docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in ranked if score >= score_threshold][:top_k]