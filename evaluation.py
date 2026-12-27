import pandas as pd

def evaluate_at_k(results, qrels, k):
    results = results[results["rank"] <= k]

    positive_qrels = qrels[qrels["score"] > 0]

    merged = results.merge(
        positive_qrels,
        on=["query-id", "corpus-id"],
        how="left"
    )

    total_relevant = positive_qrels.groupby(["query-id"])["corpus-id"].count()

    relevant_retrieved = merged.groupby(["query-id"])["score"].count()

    precision = relevant_retrieved / k
    recall = relevant_retrieved / total_relevant

    return pd.DataFrame({
        "relevant_retrieved": relevant_retrieved,
        "total_relevant": total_relevant,
        "precision": precision,
        "recall": recall
    }).reset_index()

if __name__ == "__main__":
    results = pd.DataFrame({
        "query-id": ["Q1", "Q1", "Q2", "Q2"],
        "corpus-id": ["D1", "D2", "D2", "D1"],
        "rank": [1, 2, 1, 2],
        "similarity": [1.0, 0.6, 0.8, 0.0]
    })

    qrels = pd.DataFrame({
        "query-id": ["Q1", "Q1", "Q2"],
        "corpus-id": ["D1", "D3", "D2"],
        "score": [2, 1, 2]
    })

    k = 2

    print(evaluate_at_k(results, qrels, k))