from data_loader import load_data, validate_data

from transformers import AutoTokenizer
import pandas as pd

tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-small-v2")

corpus_df, queries_df, qrels_df = load_data("nfcorpus", split="dev")

texts = (
    "passage: "
    + corpus_df["title"].fillna("")
    + " "
    + corpus_df["text"]
).tolist()

encoded = tokenizer(
    texts,
    truncation=False,
    padding=False
)

token_lengths = pd.Series(map(len, encoded["input_ids"]))
print(token_lengths)
print(token_lengths.mean())
print(token_lengths.median())
print(token_lengths.max())
print(f"{(token_lengths > 256).mean():.2%}")
print(f"{(token_lengths > 512).mean():.2%}")