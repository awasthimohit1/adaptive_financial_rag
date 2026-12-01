import uuid
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from src.config import QDRANT_URL, COLLECTION_NAME, EMBEDDING_MODEL

client = QdrantClient(url=QDRANT_URL)
embed_model = BGEM3FlagModel(EMBEDDING_MODEL, use_fp16=False, devices=["cpu"])


def create_collection(collection_name: str = COLLECTION_NAME):
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config={"dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )


def index_markdown(
    md_text: str,
    company: str,
    year: int,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 64,
):
    parent_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")]
    )
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

    parents = parent_splitter.split_text(md_text)
    points = []

    for parent in parents:
        parent_id = str(uuid.uuid4())
        parent_content = parent.page_content[:8000]
        children = child_splitter.split_text(parent_content)

        for child_text in children:
            encoded = embed_model.encode(child_text, return_dense=True, return_sparse=True)
            sparse_dict = encoded["lexical_weights"]

            points.append(
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector={
                        "dense": encoded["dense_vecs"].tolist(),
                        "sparse": models.SparseVector(
                            indices=[int(k) for k in sparse_dict.keys()],
                            values=[float(v) for v in sparse_dict.values()],
                        ),
                    },
                    payload={
                        "child_text": child_text,
                        "parent_text": parent_content,
                        "parent_id": parent_id,
                        "company": company,
                        "year": year,
                    },
                )
            )

            if len(points) >= batch_size:
                client.upsert(collection_name=collection_name, points=points)
                points = []

    if points:
        client.upsert(collection_name=collection_name, points=points)