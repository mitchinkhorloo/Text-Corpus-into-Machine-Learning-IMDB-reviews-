# Text Preprocessing Ablation

Ablation study comparing how different text preprocessing steps affect classification performance.

## What it does

Runs the same classifier across several preprocessing configs (lemmatization, stopword removal, deduplication, etc.) and reports mean and std of F1 and accuracy over multiple runs.

## Setup

    pip install -r requirements.txt

## Usage

    python ablation.py

Results are printed as a table with F1, accuracy, vocab size, and doc count per config.

## Configs

- `config_general`: default preprocessing
- `config_raw`: no preprocessing
- `config_do_not_lemmatize`: skip lemmatization
- `config_remove_stopwords`: remove stopwords
- `config_remove_near_dups`: remove near-duplicate docs
- `config_do_not_remove_dups`: keep duplicates
- `config_do_not_expand`: skip contraction expansion
- `config_larger_min_tokens`: higher minimum token threshold

## Results

All configs score about 0.88 F1 and are within noise of each other.
