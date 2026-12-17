# Fake News Detection

A Python-based fake-news detection project that compares traditional NLP features with a BERT tokenizer pipeline.

## Overview

The project trains a machine-learning classifier to label news articles as **FAKE** or **REAL**. It uses article titles and text, cleans the text, converts it into numerical features, and evaluates the resulting predictions.

The main Python script implements an end-to-end workflow:

1. Loads a local fake/real news dataset.
2. Combines the article headline and body.
3. Removes punctuation and common English stopwords.
4. Splits the data into training and test sets.
5. Converts text into TF-IDF features.
6. Trains a Logistic Regression classifier.
7. Reports accuracy, precision, recall, F1-score, a classification report, and a confusion matrix.
8. Supports live article testing and stores feedback for retraining.

The included Jupyter notebook demonstrates the BERT preparation stage. It loads `bert-base-uncased`, cleans escaped Unicode text, and tokenizes training, validation, and test samples with padding and truncation to 128 tokens. It also prints a token-level example showing `[CLS]`, WordPiece tokens, `[SEP]`, `[PAD]`, input IDs, and the attention mask.

## Project Files

- `Abhigna_Vishwanadhula_fake_news.py` - Complete fake-news classification and human-feedback workflow.
- `Abhigna_Vishwanadhula_fake_or_real_news.csv` - Labeled fake/real news dataset.
- `BERT_Sentiment_Analysis.ipynb` - BERT tokenizer and tokenization example.
- `Abhigna_Vishwanadhula_feedback_book.csv` - Human-corrected article feedback used for retraining.
- `Abhigna_Vishwanadhula_tested_articles_log.csv` - Log of articles tested through the interactive classifier.
- `requirements.txt` - Python dependencies.

## Installation

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords punkt punkt_tab
```

Run the interactive classifier from the project directory:

```bash
python Abhigna_Vishwanadhula_fake_news.py
```

Enter a headline and article text when prompted. Press `q` to end the interactive session.

For the BERT notebook, open `BERT_Sentiment_Analysis.ipynb` in Jupyter Notebook or JupyterLab. The notebook expects `train_ds`, `val_ds`, and `test_ds` to be available as Hugging Face Dataset objects.

## Method

The classifier uses:

- **Regex cleaning** to remove non-letter characters and normalize case.
- **NLTK tokenization** and stopword removal to reduce noise.
- **TF-IDF vectorization** with up to 5,000 features.
- **Logistic Regression** for binary classification.

TF-IDF is fitted only on training data, preventing test-data information from leaking into the model.

## Human-in-the-loop Retraining

After a live prediction, the program asks whether it was correct:

- Correct predictions are logged with the original predicted label.
- Incorrect predictions are inverted to the expected label.
- Corrected examples are saved to the feedback CSV.
- The TF-IDF model is retrained with the corrected examples.

This makes the project a simple continuously learning workflow, although production use would require stronger validation, model versioning, privacy controls, and regular evaluation.
