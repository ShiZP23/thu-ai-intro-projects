# Introduction to Artificial Intelligence - Course Projects

This repository collects three projects completed for **Introduction to Artificial Intelligence** at Tsinghua University in Spring 2025. The projects span probabilistic language modeling, neural text classification, and adversarial search.

## Projects

| Project | Core methods | Main result |
| --- | --- | --- |
| [Pinyin IME](pinyin-ime/) | HMM formulation, unigram/bigram language model, Viterbi decoding, Laplace-style fallback | 39.52% sentence accuracy and 83.78% character-level accuracy |
| [Sentiment Classification](sentiment-classification/) | Pretrained Word2Vec, MLP, TextCNN, bidirectional LSTM, early stopping, controlled hyperparameter studies | Best test macro-F1: 0.8617 (MLP) |
| [Connect Four AI](connect-four-ai/) | Minimax search, alpha-beta pruning, heuristic move ordering, dynamic search depth, threat-aware evaluation | 74 wins in 100 platform matches |

## Repository Scope

This is a curated portfolio version of the original coursework. It contains the implementation and compact reproduction notes, but excludes course-provided datasets, large pretrained embeddings, news corpora, generated binaries, and grading infrastructure.

Each subdirectory documents the required external data and the corresponding run commands.

## Skills Demonstrated

- Classical AI: dynamic programming, probabilistic graphical models, adversarial search, alpha-beta pruning.
- Machine learning: PyTorch model implementation, pretrained embeddings, early stopping, macro-F1 evaluation, hyperparameter ablation.
- Systems and evaluation: C++ preprocessing and decoding, Python training pipelines, reproducible metrics, runtime-aware search.

## Academic Integrity

These implementations are archived for portfolio and research-training purposes. If you are currently taking a course with similar assignments, follow your institution's collaboration and submission policies.
