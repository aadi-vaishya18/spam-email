# Spam Email Classifier

A minimal spam email detection tool powered by **Naive Bayes** and **SVM**, with a live dark-grey web interface.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
python app.py
```

The first run will automatically download and train on the **SMS Spam Collection** dataset.  
Open **http://localhost:5000** in your browser.

---

## How It Works

| Component | Detail |
|-----------|--------|
| Dataset | UCI SMS Spam Collection (~5,500 messages) |
| Features | TF-IDF (unigrams + bigrams, top 8,000) |
| Models | MultinomialNB · LinearSVC |
| Backend | Flask (REST API) |
| Frontend | Vanilla HTML/CSS/JS (no frameworks) |

---

## API

`POST /predict`

```json
// Request
{ "text": "Congratulations! You've won a free prize..." }

// Response
{
  "label": "SPAM",
  "confidence": 0.97,
  "nb": { "label": "SPAM", "confidence": 0.97 },
  "svm": { "label": "SPAM", "confidence": 1.0 },
  "top_words": ["free", "prize", "won", "congratulations"]
}
```
