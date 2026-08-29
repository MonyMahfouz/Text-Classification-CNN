# Text Classification — CNN with Word Embeddings

A Kim-CNN style text classifier: embedding layer → parallel 1D
convolutions (kernel widths 3/4/5) with max-pooling → dense classification
head. Built from scratch in PyTorch (no pretrained embeddings required,
though you can swap in GloVe/Word2Vec easily).

- **Tech:** PyTorch, pandas
- **Pipeline:** tokenize → build vocabulary from training data → pad/encode
  → train CNN → evaluate per epoch

## Run
```bash
pip install -r requirements.txt
python train.py --data data/news.csv --epochs 5
```
Expects a CSV with columns `text,label`. If `--data` isn't found, a
bundled synthetic 4-topic news dataset (`data/news_sample.csv`) is
generated and used automatically.

## Real dataset
**AG News** (4-class topic classification):
https://huggingface.co/datasets/ag_news

## Output
`outputs/textcnn.pt`, `outputs/vocab.json`, `outputs/history.json`
