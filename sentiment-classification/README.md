# Neural Sentiment Classification

This project compares three PyTorch classifiers for binary sentiment analysis using 50-dimensional pretrained Word2Vec embeddings.

## Models

- **MLP:** mean-pooled embeddings, a 256-unit ReLU layer, dropout, and a two-class output layer.
- **TextCNN:** convolution widths 3, 4, and 5 with 100 filters per width, global max pooling, dropout, and classification.
- **Bidirectional LSTM:** a two-layer, 100-unit-per-direction BiLSTM followed by dropout and classification.

All models use Adam, cross-entropy loss, macro-F1 evaluation, and validation-based early stopping with best-checkpoint restoration.

## Baseline Results

| Model | Best validation F1 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: |
| MLP | 0.8485 | 86.18% | **0.8617** |
| TextCNN | 0.8465 | 85.09% | 0.8509 |
| Bidirectional LSTM | 0.8387 | 84.55% | 0.8451 |

Controlled experiments also examined early-stopping patience, convolution widths and filter counts, batch size, dropout, and learning rate. The best observed test macro-F1 in the parameter study was **0.8726**.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The course-provided dataset and pretrained embedding are not included. Place the following files in this directory:

```text
train.txt
validation.txt
test.txt
wiki_word2vec_50.bin
```

Each data row should contain `label<TAB>tokenized text`.

## Run

```bash
python MLP.py
python CNN.py
python RNN.py
```

The `figures/` directory contains the model diagrams and training-loss curves generated for the course report.
