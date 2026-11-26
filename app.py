"""
Spam Email Classifier — Flask Backend
Trains Naive Bayes and SVM on SMS Spam Collection dataset.
Run: python app.py
"""

import os
import io
import csv
import joblib
import urllib.request
import zipfile
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODEL_DIR  = BASE_DIR / "models"
DATA_PATH  = BASE_DIR / "data" / "spam.csv"
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00228/smsspamcollection.zip"
)
FALLBACK_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
    "master/data/sms.tsv"
)

app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")

# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────
def download_dataset():
    """Download SMS Spam Collection dataset if not present."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists():
        return

    print("⬇  Downloading dataset …")
    try:
        # Try primary source (zip)
        zip_bytes, _ = urllib.request.urlretrieve(DATASET_URL)
        with zipfile.ZipFile(zip_bytes) as z:
            with z.open("SMSSpamCollection") as f:
                lines = f.read().decode("utf-8", errors="ignore").splitlines()
        rows = [line.split("\t", 1) for line in lines if "\t" in line]
        with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label", "text"])
            writer.writerows(rows)
        print(f"✓  Dataset saved → {DATA_PATH}")
    except Exception as e:
        print(f"⚠  Primary source failed ({e}). Trying fallback …")
        try:
            resp = urllib.request.urlopen(FALLBACK_URL, timeout=15)
            lines = resp.read().decode("utf-8", errors="ignore").splitlines()
            rows = [line.split("\t", 1) for line in lines if "\t" in line]
            with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["label", "text"])
                writer.writerows(rows)
            print(f"✓  Dataset saved via fallback → {DATA_PATH}")
        except Exception as e2:
            print(f"✗  Could not download dataset: {e2}")
            # Create a minimal built-in dataset so the app still works
            _write_builtin_dataset()


def _write_builtin_dataset():
    """Tiny built-in dataset so the app works offline."""
    samples = [
        ("spam", "Free entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005."),
        ("spam", "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward!"),
        ("spam", "Congratulations! You've won a 1 week FREE membership in our £100,000 Prize Jackpot!"),
        ("spam", "You have won a Nokia 6610. Call 09061701461 to claim your prize. Terms apply."),
        ("spam", "Urgent! Your Mobile number has been awarded with a £2,000 Bonus Caller Prize."),
        ("spam", "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575."),
        ("spam", "England v Macedonia - dont miss the goals/team news. Txt ur national team to 87077"),
        ("spam", "Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free!"),
        ("spam", "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010"),
        ("spam", "Todays Voda numbers ending with 7634 are selected to receive a $350 award. Speak to a live operator now. 1-884-958-5765"),
        ("spam", "FREE MESSAGE: Txt word FUN to 89080 and get a secret!" ),
        ("spam", "Claim your FREE prize. Text YES to 83600 NOW!"),
        ("ham",  "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight."),
        ("ham",  "K..give back my thanks."),
        ("ham",  "So ü pay first lar... Thats the more important."),
        ("ham",  "I'm sorry, I'll call later."),
        ("ham",  "What you doing now? Can you talk? Got something to tell you."),
        ("ham",  "Nah I don't think he goes to usf, he lives around here though."),
        ("ham",  "Even my brother is not like to speak with me. They treat me like aids patent."),
        ("ham",  "As per your request 'Melle Melle (Oru Minnaminunginte Nurungu Vettam)' has been set as your callertune."),
        ("ham",  "I done the cleaning of living room, dining room kitchen without any help and you still say that i am slow"),
        ("ham",  "Yep, by the pretty sculpture"),
        ("ham",  "Yes, I'll be there in 10 minutes."),
        ("ham",  "Looking forward to seeing you at the meeting tomorrow."),
        ("ham",  "Can you send me the report when you get a chance?"),
        ("ham",  "Let me know if you need anything else."),
    ]
    with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])
        writer.writerows(samples)
    print(f"✓  Built-in dataset written → {DATA_PATH}")


def load_dataset():
    """Load dataset into lists."""
    texts, labels = [], []
    with open(DATA_PATH, encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "").strip().lower()
            text  = row.get("text", "").strip()
            if label in ("spam", "ham") and text:
                texts.append(text)
                labels.append(1 if label == "spam" else 0)
    return texts, labels


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
def train_models():
    """Train NB and SVM pipelines; save to disk."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    nb_path  = MODEL_DIR / "naive_bayes.joblib"
    svm_path = MODEL_DIR / "svm.joblib"
    vec_path = MODEL_DIR / "vectorizer.joblib"

    if nb_path.exists() and svm_path.exists() and vec_path.exists():
        print("✓  Pre-trained models found, loading …")
        nb  = joblib.load(nb_path)
        svm = joblib.load(svm_path)
        vec = joblib.load(vec_path)
        return nb, svm, vec

    print("🔧  Training models …")
    texts, labels = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Shared vectorizer
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        stop_words="english",
    )
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec  = vec.transform(X_test)

    # Naive Bayes
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_train_vec, y_train)

    # SVM with probability calibration
    svm_base = LinearSVC(C=1.0, max_iter=2000, class_weight="balanced")
    svm = CalibratedClassifierCV(svm_base, cv=3)
    svm.fit(X_train_vec, y_train)

    # Report
    print("\n── Naive Bayes ──")
    print(classification_report(y_test, nb.predict(X_test_vec), target_names=["ham", "spam"]))
    print("── SVM ──")
    print(classification_report(y_test, svm.predict(X_test_vec), target_names=["ham", "spam"]))

    joblib.dump(nb,  nb_path)
    joblib.dump(svm, svm_path)
    joblib.dump(vec, vec_path)
    print(f"✓  Models saved → {MODEL_DIR}")

    return nb, svm, vec


# ─────────────────────────────────────────────
# Feature explanation
# ─────────────────────────────────────────────
def top_spam_words(text: str, vectorizer, nb_model, n=8):
    """Return the top n features that pushed toward SPAM class."""
    vec_text = vectorizer.transform([text])
    feature_names = np.array(vectorizer.get_feature_names_out())

    # NB log-probability difference (spam - ham)
    log_prob_diff = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]

    # Mask: only features present in the input
    input_mask = vec_text.toarray()[0] > 0
    scores = log_prob_diff * input_mask

    top_indices = scores.argsort()[-n:][::-1]
    words = [feature_names[i] for i in top_indices if scores[i] > 0]
    return words[:n]


# ─────────────────────────────────────────────
# Flask routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(str(BASE_DIR), "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    vec_text = VECTORIZER.transform([text])

    # Naive Bayes
    nb_proba  = NB_MODEL.predict_proba(vec_text)[0]
    nb_label  = "SPAM" if nb_proba[1] > 0.5 else "LEGITIMATE"
    nb_conf   = float(max(nb_proba))

    # SVM
    svm_proba  = SVM_MODEL.predict_proba(vec_text)[0]
    svm_label  = "SPAM" if svm_proba[1] > 0.5 else "LEGITIMATE"
    svm_conf   = float(max(svm_proba))

    # Ensemble: average probabilities
    avg_spam   = (nb_proba[1] + svm_proba[1]) / 2
    final_label = "SPAM" if avg_spam > 0.5 else "LEGITIMATE"
    final_conf  = float(avg_spam if final_label == "SPAM" else 1 - avg_spam)

    # Top triggering words
    words = top_spam_words(text, VECTORIZER, NB_MODEL)

    return jsonify({
        "label":      final_label,
        "confidence": round(final_conf, 4),
        "spam_score": round(float(avg_spam), 4),
        "nb":  {"label": nb_label,  "confidence": round(nb_conf,  4)},
        "svm": {"label": svm_label, "confidence": round(svm_conf, 4)},
        "top_words": words,
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    download_dataset()
    NB_MODEL, SVM_MODEL, VECTORIZER = train_models()
    print("\n🚀  Server running → http://localhost:5000\n")
    app.run(debug=False, port=5000)
