import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from data_loader import load_data, validate_data
from embedding import embed_documents, embed_queries, validate_embeddings
from evaluation import evaluate_at_k

def retrieve(query_embeddings, corpus_embeddings, query_ids, corpus_ids, k=50) ->pd.DataFrame:
    similarity_matrix = query_embeddings @ corpus_embeddings.T
    top_k_idx = np.argsort(similarity_matrix, axis=1)[:, -k:][:, ::-1]

    top_k_scores = np.take_along_axis(similarity_matrix, top_k_idx, axis=1)

    top_k_doc_ids = np.asarray(corpus_ids)[top_k_idx]

    return pd.DataFrame({
        "query-id": np.repeat(query_ids, k),
        "corpus-id": top_k_doc_ids.ravel(),
        "rank": np.tile(np.arange(1, k+1), len(query_ids)),
        "similarity": top_k_scores.ravel()
    })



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

    results = retrieve(query_embeddings, corpus_embeddings, queries_df["_id"].to_numpy(), corpus_df["_id"].to_numpy())


    rows = []
    for k in [1, 5, 10, 50]:
        metrics = evaluate_at_k(results, qrels_df, k)

        R = metrics["total_relevant"]
        max_retrieved = R.clip(upper=k)
        rows.append({
            "k": k,
            "Actual Precision": metrics["precision"].mean(),
            "Maximum Precision": (max_retrieved / k).mean(),
            "Actual Recall": metrics["recall"].mean(),
            "Maximum Recall": (max_retrieved / R).mean()
        })

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))