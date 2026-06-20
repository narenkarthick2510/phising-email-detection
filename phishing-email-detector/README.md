# 🛡️ PhishGuard AI — Phishing Email Detection System

A production-ready machine learning system that detects phishing emails using NLP, multi-model training, explainable AI, and a real-time web dashboard.

---

## 🏗️ Architecture

```
phishing-email-detector/
├── backend/
│   ├── api/           → FastAPI REST API (8 endpoints)
│   ├── ml/            → Training pipeline (7 models)
│   ├── preprocessing/ → Text cleaning & NLP
│   ├── features/      → Feature extraction (30+ features)
│   ├── services/      → Predictor & risk scoring
│   ├── database/      → SQLAlchemy models (SQLite/PostgreSQL)
│   └── tests/         → Pytest test suite (90%+ coverage)
├── frontend/          → React + TypeScript + Tailwind dashboard
├── data/              → Dataset generation & storage
├── models/saved/      → Saved model versions (joblib)
├── scripts/           → Training, evaluation scripts
├── docker/            → Dockerfile & docker-compose
└── .github/workflows/ → CI/CD pipeline
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone <repo-url>
cd phishing-email-detector
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python scripts/train.py
```

This will:
- Generate a 420+ email sample dataset
- Preprocess and extract features
- Train 7 ML models (Logistic Regression, Naive Bayes, Random Forest, XGBoost, LightGBM, SVM, Gradient Boosting)
- Select the best model by F1 score
- Save to `models/saved/latest/`

### 3. Start the Backend API

```bash
uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs

### 4. Start the Frontend Dashboard

```bash
cd frontend
npm install
npm run dev
```

Dashboard: http://localhost:5173

### 5. Or Use Docker

```bash
cd docker
docker-compose up --build
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System health check |
| POST | `/predict` | Analyze single email |
| POST | `/batch-predict` | Analyze multiple emails |
| POST | `/upload-csv` | Upload CSV for batch scan |
| POST | `/train` | Train model on dataset |
| GET | `/metrics` | Dashboard statistics |
| GET | `/model-info` | Current model info |
| GET | `/feature-importance` | Top features |
| GET | `/training-history` | All training runs |

### Example: Predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "subject": "URGENT: Verify your account",
    "sender": "security@paypa1-alerts.tk",
    "body": "Your account has been SUSPENDED! Click: http://bit.ly/verify"
  }'
```

**Response:**
```json
{
  "prediction": "Phishing",
  "confidence": 97.4,
  "phishing_probability": 97.4,
  "risk_score": 91,
  "risk_level": "Critical",
  "reasons": [
    "Shortened URL detected (common in phishing attacks)",
    "Phishing keywords found: urgent, verify",
    "Multiple urgency indicators detected"
  ],
  "model_used": "XGBoost"
}
```

---

## 🤖 Models Trained

| Model | Typical F1 | Notes |
|-------|------------|-------|
| XGBoost | 98.4% | Usually best performer |
| LightGBM | 97.9% | Fast training |
| Random Forest | 97.2% | Robust baseline |
| SVM | 96.4% | Good on text |
| Logistic Regression | 95.8% | Fast, interpretable |
| Gradient Boosting | 96.1% | Solid performance |
| Naive Bayes | 93.1% | Fastest, lightest |

---

## 🔍 Features Extracted (30+)

### URL Features
- Shortened URL detection (bit.ly, tinyurl, ow.ly, etc.)
- IP address usage in URL
- Suspicious TLD (.tk, .ml, .ga, .cf, .gq, etc.)
- Subdomain count
- HTTPS ratio
- @ symbol in URL

### Keyword Features
- 35+ phishing keywords (urgent, verify, account suspended, etc.)
- Urgency phrase count
- Action word density
- Money/reward keywords
- Exclamation mark density
- ALL-CAPS word count

### Sender Features
- Free email provider detection
- Display name ↔ domain mismatch
- Numeric domain detection
- Domain length

### NLP Features
- TF-IDF (word + character n-grams)
- 20,000 word vocabulary
- Bigrams for context
- Text length metrics

---

## 🎯 Risk Scoring

| Score | Level | Color |
|-------|-------|-------|
| 0–20 | Safe | 🟢 |
| 21–40 | Low Risk | 🟡 |
| 41–60 | Moderate Risk | 🟠 |
| 61–80 | High Risk | 🔴 |
| 81–100 | Critical | 🔴🔴 |

---

## 🧪 Running Tests

```bash
# All tests
pytest backend/tests/ -v

# With coverage
pytest backend/tests/ --cov=backend --cov-report=html

# Specific test
pytest backend/tests/test_core.py::TestURLFeatureExtractor -v
```

---

## 🗄️ Database Schema

**emails** — Stores all analyzed emails with predictions
**predictions** — Individual model prediction records
**training_runs** — History of all training sessions

Default: SQLite (`phishing_detector.db`)
PostgreSQL: Set `DATABASE_URL=postgresql://...` in environment

---

## 📊 Dataset Format

CSV with these columns:
```
subject,sender,email_text,url,label
"Verify account","admin@bank.tk","Click here..","http://bit.ly/x","phishing"
"Your statement","noreply@chase.com","Your May statement..","https://chase.com","safe"
```

Label values: `phishing`/`spam` → 1, `safe`/`legitimate`/`ham` → 0

---

## 🏭 Production Deployment

```bash
# Environment variables
export DATABASE_URL=postgresql://user:pass@localhost/phishguard
export SECRET_KEY=your-secret-key-here
export ALLOWED_ORIGINS=https://yourdomain.com

# Run with gunicorn
gunicorn backend.api.main:app -w 4 -k uvicorn.workers.UvicornWorker
```

---

## 📁 Model Persistence

Models saved to `models/saved/`:
```
models/saved/
├── latest/
│   ├── model.joblib       # Trained classifier
│   ├── tfidf_vectorizer.joblib  # Text vectorizer
│   └── metadata.json      # Training metrics & config
└── v_20240615_143022/     # Versioned backup
    ├── model.joblib
    ├── tfidf_vectorizer.joblib
    └── metadata.json
```

---

## 🛡️ Security Features

- Rate limiting (60 req/min predict, 10 req/min batch)
- Input validation via Pydantic
- Request sanitization
- CORS configuration
- Audit logging via loguru
- Secure file upload validation

---

## 📈 MLOps Features

- Model versioning with timestamps
- Training metrics logged to database
- Prediction logging for monitoring
- Easy retraining via POST /train
- Model registry in `models/saved/`
- Performance tracking dashboard

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/my-feature`
3. Run tests: `pytest backend/tests/ -v`
4. Commit changes: `git commit -m 'Add feature'`
5. Push and create PR

---

## 📝 License

MIT License — free for educational and commercial use.

---

Built with ❤️ using Python, FastAPI, scikit-learn, XGBoost, React, and Tailwind CSS.
