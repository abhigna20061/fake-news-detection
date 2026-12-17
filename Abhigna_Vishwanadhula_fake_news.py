import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK's dictionary of stopwords and its tokenizer rules (only runs once)
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# 1. Load from the local CSV we saved in Phase 1
print("1. Loading local dataset...")
df = pd.read_csv("Abhigna_Vishwanadhula_fake_or_real_news.csv")
df['label_num'] = df['label'].map({'FAKE': 0, 'REAL': 1})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Combine the 'title' and 'text' columns so the AI reads both the headline and the article!
df['full_content'] = df['title'] + " " + df['text']

# Load English stopwords into a Python 'set' (O(1) instant lookup speed!)
stop_words = set(stopwords.words('english'))

# 2. Define our Phase 2 NLP Cleaning Pipeline
def clean_text(text):
    # Step A: Regex - Replace anything that is NOT a letter (a-z, A-Z) with a space, then lowercase it
    text = re.sub(r'[^a-zA-Z]', ' ', str(text)).lower()
    
    # Step B: Tokenization - Chop the string into individual word tokens
    tokens = word_tokenize(text)
    
    # Step C: Stopword Removal - Keep only words that are NOT in stop_words and are > 2 letters long
    cleaned_tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    
    # Join the cleaned tokens back into a single string for Phase 3
    return " ".join(cleaned_tokens)

print("2. Cleaning, tokenizing, and removing stopwords from 6,335 articles... (takes ~20-30 seconds)")
df['clean_text'] = df['full_content'].apply(clean_text)

# Compare Before vs. After on the very first article!
print("\n--- BEFORE CLEANING (First 150 chars) ---")
print(df['full_content'].iloc[0][:150])

print("\n--- AFTER CLEANING (First 150 chars) ---")
print(df['clean_text'].iloc[0][:150])

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# ==========================================
# PHASE 3: TRAIN/TEST SPLIT & TF-IDF VECTORIZATION
# ==========================================
print("\n=== PHASE 3: VECTORIZATION (NO DATA LEAKAGE) ===")

# 1. Split BEFORE vectorizing: 80% Study Material (Train), 20% Final Exam (Test)
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], 
    df['label_num'], 
    test_size=0.2, 
    random_state=42
)
print(f"Training articles: {len(X_train)} | Testing articles: {len(X_test)}")

# 2. Initialize TF-IDF (keep top 5,000 most informative words)
tfidf = TfidfVectorizer(max_features=5000)

# 3. FIT and transform on Training data ONLY, then transform Test data
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"TF-IDF Matrix Shape (Train): {X_train_tfidf.shape} -> (Articles, Unique Word Features)")

# ==========================================
# PHASE 4: MODEL TRAINING & EVALUATION
# ==========================================
print("\n=== PHASE 4: MODEL TRAINING & EVALUATION ===")

# 1. Initialize and train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# 2. Predict on the unseen 20% Final Exam (X_test_tfidf)
y_pred = model.predict(X_test_tfidf)

# 3. Calculate the 4 required assignment metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy  : {acc * 100:.2f}%")
print(f"Precision : {prec * 100:.2f}%")
print(f"Recall    : {rec * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")

print("\n--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['FAKE (0)', 'REAL (1)']))

print("--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

import os

# ==========================================
# PHASE 5: LIVE EVALUATION & HUMAN-IN-THE-LOOP RETRAINING
# ==========================================
LOG_FILE = "Abhigna_Vishwanadhula_tested_articles_log.csv"
BOOK_FILE = "Abhigna_Vishwanadhula_feedback_book.csv"

def load_feedback_into_training(X_tr, y_tr):
    """Loads previously corrected articles from Abhigna_Vishwanadhula_feedback_book.csv into X_train only."""
    if os.path.exists(BOOK_FILE):
        book_df = pd.read_csv(BOOK_FILE)
        if len(book_df) > 0:
            book_clean = book_df['full_content'].apply(clean_text)
            book_labels = book_df['true_label'].map({'FAKE': 0, 'REAL': 1})
            X_tr = pd.concat([X_tr, book_clean], ignore_index=True)
            y_tr = pd.concat([y_tr, book_labels], ignore_index=True)
            print(f"[Memory Loaded] Added {len(book_df)} verified corrections from '{BOOK_FILE}' to training set.")
    return X_tr, y_tr

def retrain_model(X_tr, y_tr):
    """Re-fits TF-IDF + Logistic Regression on updated training set (X_test stays untouched!)."""
    X_tr_vec = tfidf.fit_transform(X_tr)
    X_te_vec = tfidf.transform(X_test)
    model.fit(X_tr_vec, y_tr)
    new_acc = accuracy_score(y_test, model.predict(X_te_vec))
    print(f"[Retrained!] Judge Sigmoid updated on {len(X_tr)} articles | Locked Exam Accuracy: {new_acc * 100:.2f}%")

# First, check if we already have past lessons saved in Abhigna_Vishwanadhula_feedback_book.csv
X_train, y_train = load_feedback_into_training(X_train, y_train)
if os.path.exists(BOOK_FILE):
    retrain_model(X_train, y_train)

print("\n=== PHASE 5: LIVE ARTICLE TESTER (Type 'q' to quit) ===")
while True:
    title = input("\nPaste Article Headline (or 'q' to exit): ").strip()
    if title.lower() == 'q':
        break
    body = input("Paste Article Text (or press Enter to test headline only): ").strip()
    full_article = f"{title} {body}".strip()

    # 1. Run the exact same pipeline: Clean -> Vectorize -> Predict + Confidence
    cleaned = clean_text(full_article)
    vec = tfidf.transform([cleaned])
    pred_num = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]  # [P(FAKE), P(REAL)]
    pred_label = "REAL" if pred_num == 1 else "FAKE"
    confidence = probs[pred_num] * 100

    print(f"\n>>> Judge Sigmoid's Verdict: {pred_label} (Confidence: {confidence:.2f}%)")

    # 2. Ask the Human Oracle for feedback
    feedback = input("Was this prediction correct? (y/n): ").strip().lower()
    if feedback == 'y':
        true_label = pred_label
        was_correct = True
    else:
        true_label = "FAKE" if pred_label == "REAL" else "REAL"
        was_correct = False

    # 3. Always save the test record into the separate log file
    log_row = pd.DataFrame([{
        "title": title,
        "text": body,
        "predicted_label": pred_label,
        "confidence": round(confidence, 2),
        "was_correct": was_correct,
        "true_label": true_label
    }])
    log_row.to_csv(LOG_FILE, mode='a', header=not os.path.exists(LOG_FILE), index=False)
    print(f"[Logged] Saved evaluation to '{LOG_FILE}'.")

    # 4. If Judge Sigmoid got it WRONG, throw it into Abhigna_Vishwanadhula_feedback_book.csv and retrain live!
    if not was_correct:
        book_row = pd.DataFrame([{"full_content": full_article, "true_label": true_label}])
        book_row.to_csv(BOOK_FILE, mode='a', header=not os.path.exists(BOOK_FILE), index=False)
        print(f"[Added to Book] Saved corrected article as '{true_label}' in '{BOOK_FILE}'.")

        X_train = pd.concat([X_train, pd.Series([cleaned])], ignore_index=True)
        y_train = pd.concat([y_train, pd.Series([1 if true_label == "REAL" else 0])], ignore_index=True)
        retrain_model(X_train, y_train)