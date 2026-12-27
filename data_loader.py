from pathlib import Path
import pandas as pd    

def load_data(data_dir, split='dev'):
    data_dir = Path(data_dir)

    corpus = pd.read_json(data_dir / 'corpus.jsonl', lines=True)
    queries = pd.read_json(data_dir / 'queries.jsonl', lines=True)
    qrels = pd.read_csv(data_dir / 'qrels' / f'{split}.tsv', sep='\t')

    return corpus, queries, qrels

def validate_frame(df, name, required, unique_key):
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"{name}: missing columns {missing}")

    if df.empty:
        raise ValueError(f"{name}: empty dataset")

    if df[required].isna().any().any():
        raise ValueError(f"{name}: missing values")

    if df.duplicated(subset=unique_key).any():
        raise ValueError(f"{name}: duplicate keys")

def validate_data(corpus, queries, qrels):
    validate_frame(
        corpus, "Corpus",
        required=["_id", "text"],
        unique_key=["_id"]
    )

    validate_frame(
        queries, "Queries",
        required=["_id", "text"],
        unique_key=["_id"]
    )

    validate_frame(
        qrels, "Qrels",
        required=["query-id", "corpus-id", "score"],
        unique_key=["query-id", "corpus-id"]
    )

    if not qrels["query-id"].isin(queries["_id"]).all():
        raise ValueError("Qrels: unknown query ID")

    if not qrels["corpus-id"].isin(corpus["_id"]).all():
        raise ValueError("Qrels: unknown corpus ID")

    if not qrels["score"].isin([1, 2]).all():
        raise ValueError("Qrels: invalid relevance score")


corpus, queries, qrels = load_data("nfcorpus", split="dev")

validate_data(corpus, queries, qrels)

queries = queries[queries["_id"].isin(qrels["query-id"])].copy()