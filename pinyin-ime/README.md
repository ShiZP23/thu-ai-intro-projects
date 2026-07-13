# Pinyin IME with a Bigram Language Model

This project converts space-separated Pinyin syllables into Chinese characters using an HMM-style formulation and Viterbi decoding.

## Method

1. Convert the GBK news corpus to UTF-8.
2. Build Hanzi-Pinyin mappings and collect unigram and bigram counts.
3. Convert counts to log probabilities and apply a low-probability fallback to unseen transitions.
4. Run Viterbi dynamic programming over the candidate Hanzi states for each Pinyin syllable.

The preprocessing stage was implemented in C++, including character encoding conversion and JSON frequency-table generation. The decoder uses log-space probabilities to avoid numerical underflow.

## Results

- Sentence accuracy: **39.52%**
- Character-level accuracy: **83.78%**
- Evaluation set: 500 sentences
- Average decoding time reported in the course experiment: approximately **2.06 s / 500 sentences**, excluding model loading

## Build

The decoder requires a C++17 compiler. The preprocessor additionally uses `iconv` and the bundled single-header `nlohmann/json` library.

```bash
make
```

On macOS, build the preprocessor with:

```bash
make preprocess-macos
```

## Data Layout

Course-provided data and the news corpus are intentionally not included. After preprocessing, place these generated files in `data/`:

```text
data/
|-- word2pinyin.txt
|-- 1_word.txt
`-- 2_word.txt
```

Then decode from standard input:

```bash
printf 'qing hua da xue\n' | ./bin/pinyin-ime
```

## Files

- `src/preprocess.cpp`: encoding conversion and unigram/bigram count generation.
- `src/main.cpp`: model loading and Viterbi decoding.
- `evaluate.py`: sentence- and character-level evaluation utility.
