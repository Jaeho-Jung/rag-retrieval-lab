import numpy as np
from sentence_transformers import SentenceTransformer

from data_loader import load_data, validate_data


def embed_documents(model, corpus_df, batch_size=16):
    # Document 입력 구성 및 Embedding 반환
    texts = (
        "passage: "
        + corpus_df["title"].fillna("")
        + " "
        + corpus_df["text"]
    ).tolist()

    corpus_embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True
    )

    return corpus_embeddings

def embed_queries(model, queries_df, batch_size=16):
    # Query 입력 구성 및 Embedding 반환
    query_texts = (
        "query: " + queries_df["text"]
    ).tolist()

    query_embeddings = model.encode(
        query_texts,
        batch_size=batch_size,
        normalize_embeddings=True
    )

    return query_embeddings


def validate_embeddings(embeddings, expected_rows, expected_dim):
    # 차원 검증
    if embeddings.shape != (expected_rows, expected_dim):
        raise ValueError(
            f"Expected shape {(expected_rows, expected_dim)}, "
            f"got {embeddings.shape}"
        )

    # Nan, Inf 검증
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values")

    # L2 정규화 검증
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1):
        raise ValueError("Embeddings are not L2-normalized")


if __name__ == "__main__":
    # 데이터 로딩
    corpus_df, queries_df, qrels_df = load_data("nfcorpus", split="dev")

    # 데이터 검증
    validate_data(corpus_df, queries_df, qrels_df)

    queries_df = queries_df[
        queries_df["_id"].isin(qrels_df["query-id"])
    ].copy()

    # 모델 로딩
    model = SentenceTransformer("intfloat/e5-small-v2")

    # Embedding 생성 및 검증
    corpus_embeddings = embed_documents(model, corpus_df)
    query_embeddings = embed_queries(model, queries_df)

    validate_embeddings(corpus_embeddings, len(corpus_df), 384)
    validate_embeddings(query_embeddings, len(queries_df), 384)
