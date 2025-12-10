# Funnel Drop Chatbot - GenAI Engineer Take-Home

A GenAI-powered backend for fintech onboarding funnel drop-off recovery.

## 🚀 Quick Start

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate it
# Windows:
.\venv\Scripts\Activate
# Mac/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the server
uvicorn main:app --reload

# Server runs at http://localhost:8000
```

**API Docs:** http://localhost:8000/docs

---

## 📚 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | Full chatbot - reasoning + nudges + response |
| `/predict_reason` | POST | Predict drop-off reason only |
| `/nudge_user` | POST | Generate nudge messages |
| `/health` | GET | Health check |

---

## 💡 Sample Usage

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_state": {
      "user_id": "U123456",
      "stage_dropped": "ekyc",
      "error_code_history": ["EKYC_DOCUMENT_UNREADABLE"]
    },
    "query": "Why did I get stuck while uploading my PAN card?"
  }'
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│              FastAPI Endpoints                   │
│  /predict_reason  /nudge_user  /chat            │
└──────────────────────┬──────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────┐
│              Chat Orchestrator                   │
│  Intent → RAG → Reasoning → Nudges → Response   │
└──────────────────────┬──────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────┐
│           Pluggable Components                   │
│  LLMClient (swap) │ VectorStore │ Embeddings    │
└─────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
jupiter/
├── main.py              # FastAPI app
├── models.py            # Pydantic schemas
├── orchestrator.py      # Chat orchestrator
├── rag.py               # RAG pipeline
├── reasoning.py         # Drop-off reasoning
├── nudges.py            # Multi-lingual nudges
├── guardrails.py        # Compliance layer
├── evaluation.py        # Evaluation framework
├── llm_client.py        # LLM abstraction
├── embeddings.py        # Embedding abstraction
├── vector_store.py      # Vector DB abstraction
├── data/context.txt     # Knowledge base
├── test_cases.json      # Sample tests
└── docs/
    ├── architecture.pdf
    ├── fine_tuning_design.pdf
    └── evaluation_report.pdf
```

---

## ✅ Features

- **RAG Pipeline**: Hybrid retrieval + reranking + citations
- **Reasoning Engine**: Error code analysis + confidence scoring
- **Nudge Generator**: 3 styles × 2 languages (EN/HI)
- **Guardrails**: Financial advice blocking + compliance
- **Modular Design**: Swap LLM/VectorDB easily

---

## 📊 Evaluation Results

| Metric | Score |
|--------|-------|
| RAG Recall@5 | 80% ✅ |
| Nudge Helpfulness | 4.1/5 ✅ |
| Hallucination Rate | 5.3% ✅ |
| JSON Correctness | 100% ✅ |

---

## 📄 Documentation

- [Architecture](docs/architecture.pdf)
- [Fine-Tuning Design](docs/fine_tuning_design.pdf)
- [Evaluation Report](docs/evaluation_report.pdf)