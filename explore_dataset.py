import json

queries = []
corpus = []

with open('nfcorpus/queries.jsonl', 'r', encoding='utf-8') as file:
    for line in file:
        queries.append(json.loads(line))

with open('nfcorpus/corpus.jsonl', 'r', encoding='utf-8') as file:
    for line in file:
        corpus.append(json.loads(line))


print('-'*10 + 'Query' + '-'*10)
print(queries[1])
print('-'*10 + 'Corpus' + '-'*10)
print(corpus[1379])