import numpy as np
import pandas as pd

from retrieval import retrieve


def test_retrieve_top_k():
    corpus_embeddings = np.array([
        [1.0, 0.0],
        [0.6, 0.8],
        [-0.8, -0.6]
    ])

    query_embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    corpus_ids = ["D1", "D2", "D3"]
    query_ids = ["Q1", "Q2"]

    expected = pd.DataFrame({
        "query-id": ["Q1", "Q1", "Q2", "Q2"],
        "corpus-id": ["D1", "D2", "D2", "D1"],
        "rank": [1, 2, 1, 2],
        "similarity": [1.0, 0.6, 0.8, 0.0]
    })

    actual = retrieve(
        query_embeddings,
        corpus_embeddings,
        query_ids,
        corpus_ids,
        k=2
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=False,
        atol=1e-8
    )