# Funnel Drop Chatbot - Architecture Documentation

## Overview

The Funnel Drop Chatbot is a GenAI-powered system designed to help recover users who dropped off during fintech onboarding funnels (KYC, VKYC, OTP, Payment) and answer their questions about what went wrong.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              API Layer (FastAPI)                             │
├─────────────────────────────────────────────────────────────────────────────┤
│  POST /predict_reason    POST /nudge_user         POST /chat                │
│         │                      │                        │                   │
└─────────┼──────────────────────┼────────────────────────┼───────────────────┘
          │                      │                        │
          ▼                      ▼                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Chat Orchestrator                                   │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │ Intent Classifier → RAG Retriever → Reasoning → Nudge Gen → Response│   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                    │                                         │
│                         ┌──────────┼──────────┐                             │
│                         ▼          ▼          ▼                             │
│                 ┌───────────┐ ┌─────────┐ ┌────────────┐                    │
│                 │ Guardrail │ │   LLM   │ │ Evaluation │                    │
│                 │   Layer   │ │ Client  │ │  Framework │                    │
│                 └───────────┘ └─────────┘ └────────────┘                    │
└─────────────────────────────────────────────────────────────────────────────┘
          │                      │                        │
          ▼                      ▼                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Core Components                                    │
├─────────────────┬──────────────────┬───────────────────┬────────────────────┤
│  DropOff        │  Nudge           │  RAG Pipeline     │  Guardrails        │
│  Reasoning      │  Generator       │                   │                    │
│  Engine         │                  │  ┌─────────────┐  │  ┌──────────────┐  │
│                 │  - Explanatory   │  │  Chunking   │  │  │ Financial    │  │
│  - Rule-based   │  - CTA           │  │  Embedding  │  │  │ Advice Block │  │
│  - Pattern      │  - Empathetic    │  │  Retrieval  │  │  │ Compliance   │  │
│  - LLM-refined  │  - Multilingual  │  │  Reranking  │  │  │ Sanitization │  │
└─────────────────┴──────────────────┴───────────────────┴────────────────────┘
          │                      │                        │
          ▼                      ▼                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Abstract Interfaces (Pluggable)                       │
├───────────────────────────┬─────────────────────────────────────────────────┤
│     LLMClient             │           VectorStore                           │
│  ┌─────────────────┐      │        ┌─────────────────────┐                  │
│  │ DummyLLMClient  │      │        │ InMemoryVectorStore │                  │
│  │ OpenAIClient*   │      │        │ PineconeStore*      │                  │
│  │ ClaudeClient*   │      │        │ QdrantStore*        │                  │
│  └─────────────────┘      │        └─────────────────────┘                  │
│                           │                                                  │
│     EmbeddingClient       │        * = Ready for implementation             │
│  ┌─────────────────┐      │                                                  │
│  │ DummyEmbedding  │      │                                                  │
│  │ OpenAIEmbed*    │      │                                                  │
│  │ HuggingFace*    │      │                                                  │
│  └─────────────────┘      │                                                  │
└───────────────────────────┴─────────────────────────────────────────────────┘
```

---

## Data Flow

```
                         User Request
                              │
                              ▼
┌─────────────────────────────────────────────────┐
│ 1. INTENT CLASSIFICATION                         │
│    - Classify query type (dropoff_help, faq,    │
│      complaint, status_check, out_of_scope)     │
└─────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────┐
│ 2. RAG RETRIEVAL                                 │
│    - Embed query                                 │
│    - Semantic search (vector similarity)         │
│    - Keyword search (inverted index)             │
│    - Metadata boosting (stage match, topic)      │
│    - Hybrid scoring + reranking                  │
│    - Return top-k chunks with citations          │
└─────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────┐
│ 3. DROP-OFF REASONING                            │
│    - Analyze user_state signals                  │
│    - Match error code patterns                   │
│    - Apply timing/device rules                   │
│    - Use RAG context for grounding               │
│    - LLM chain-of-thought (hidden)               │
│    - Generate explanation + steps_to_fix         │
│    - Calculate confidence score                  │
└─────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────┐
│ 4. NUDGE GENERATION                              │
│    - Generate 3 nudge variants:                  │
│      • Explanatory (2-4 lines)                   │
│      • CTA (short, action-focused)               │
│      • Empathetic (supportive, non-blaming)      │
│    - Multilingual output (EN/HI)                 │
│    - Compliance-safe variant                     │
└─────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────┐
│ 5. GUARDRAILS & SANITIZATION                     │
│    - Check for financial advice                  │
│    - Remove promissory language                  │
│    - Remove blame language                       │
│    - Add disclaimers if needed                   │
└─────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────┐
│ 6. RESPONSE SYNTHESIS                            │
│    - If confidence < 0.5: use fallback message   │
│    - Compose final user_message                  │
│    - Include citations                           │
│    - Add debug info (retrieved_chunks, etc.)     │
│    - Set hallucination_flag if needed            │
└─────────────────────────────────────────────────┘
                              │
                              ▼
                      JSON Response
```

---

## Module Responsibilities

### 1. `main.py` - API Layer
- FastAPI application with 3 POST endpoints
- Dependency injection for swappable components
- Startup initialization (loads context, builds indexes)
- CORS middleware, health checks

### 2. `models.py` - Data Schemas
- Pydantic models for all request/response types
- `UserState`, `Document`, `ReasonResult`, `NudgeSet`
- API schemas with validation and examples

### 3. `llm_client.py` - LLM Abstraction
- Abstract `LLMClient` base class
- `DummyLLMClient` for testing (template-based)
- Ready for OpenAI/Claude/Llama implementation

### 4. `embeddings.py` - Embedding Abstraction
- Abstract `EmbeddingClient` base class
- `DummyEmbeddingClient` (hash-based vectors)

### 5. `vector_store.py` - Vector DB Abstraction
- Abstract `VectorStore` base class
- `InMemoryVectorStore` (cosine similarity)
- Ready for Pinecone/Qdrant/pgvector

### 6. `rag.py` - RAG Pipeline
- Document loading and fallback content
- Semantic chunking (heading-based)
- Metadata extraction
- Hybrid retrieval (semantic + keyword)
- Reranking with metadata boosts

### 7. `reasoning.py` - Drop-Off Reasoning
- `DropOffReasoningEngine` class
- Rule-based pattern matching
- Error code analysis
- Time-of-day detection
- LLM-refined explanations
- Confidence scoring

### 8. `nudges.py` - Nudge Generation
- `NudgeGenerator` class
- Three nudge styles per language
- Hindi templates for speed
- Compliance-safe variant

### 9. `orchestrator.py` - Chat Orchestration
- `ChatOrchestrator` wires all components
- Handles full /chat flow
- Low-confidence fallbacks
- Hallucination prevention

### 10. `guardrails.py` - Safety Layer
- `GuardrailLayer` for compliance
- `IntentClassifier` for routing
- Financial advice blocking
- Blame language removal

### 11. `evaluation.py` - Evaluation Framework
- RAG recall@K metrics
- Nudge helpfulness (LLM-as-judge)
- Hallucination detection
- JSON validation
- Latency tracking

---

## Design Decisions

### 1. Modular Architecture
**Decision**: All components communicate through abstract interfaces.

**Rationale**: 
- Easy to swap LLM providers (OpenAI → Claude → Llama)
- Easy to swap vector DBs (in-memory → Pinecone → Qdrant)
- Testable in isolation
- Future-proof for organizational changes

### 2. Hybrid Retrieval
**Decision**: Combine semantic search + keyword search + metadata boosting.

**Rationale**:
- Semantic search captures meaning ("video call issues" → VKYC)
- Keyword search catches exact terms (error codes)
- Metadata boost prioritizes relevant stages
- More robust than any single method

### 3. Rule-Based + LLM Reasoning
**Decision**: Use rules for known patterns, LLM for explanation generation.

**Rationale**:
- Rules are fast and deterministic
- Error code patterns are well-defined
- LLM adds natural language explanation
- Reduces hallucination risk

### 4. Fallback on Low Confidence
**Decision**: Return safe generic message if confidence < 0.5.

**Rationale**:
- Prevents hallucination of incorrect information
- Better UX than wrong answer
- Flags for human review when needed
- Maintains trust with users

### 5. Hindi Templates
**Decision**: Use pre-defined Hindi templates instead of LLM generation.

**Rationale**:
- Faster response time
- Consistent quality
- Avoids translation errors
- Can be expert-reviewed

---

## Tradeoffs

| Choice | Pros | Cons |
|--------|------|------|
| In-memory vector store | Fast, no dependencies | Limited scale, no persistence |
| Dummy LLM client | Free, predictable | Not adaptive, limited coverage |
| Rule-based reasoning | Deterministic, fast | Needs manual maintenance |
| Template-based Hindi | Consistent quality | Less personalized |
| Simple chunking | Fast, predictable | May miss semantic boundaries |

---

## Limitations

1. **No Persistence**: In-memory store loses data on restart
2. **Limited Language**: Only English + Hindi templates
3. **No Real LLM**: Dummy client returns templates
4. **Static Knowledge**: Context file is not auto-updated
5. **No User History**: Each request is independent
6. **No Authentication**: API endpoints are open

---

## Future Extensions

1. **Production Vector DB**: Add Pinecone/Qdrant integration
2. **Real LLM**: OpenAI/Claude API integration
3. **More Languages**: Add regional language support
4. **User History**: Track conversation context
5. **A/B Testing**: Compare nudge effectiveness
6. **Analytics Dashboard**: Monitor usage and success rates
7. **Fine-tuned Model**: Deploy domain-specific model
8. **Webhook Integration**: Trigger nudges via SMS/WhatsApp
9. **Admin UI**: Manage knowledge base and rules
10. **Caching Layer**: Redis for repeated queries

---

## File Structure

```
jupiter/
├── main.py                 # FastAPI application
├── models.py               # Pydantic schemas
├── llm_client.py           # LLM abstraction
├── embeddings.py           # Embedding abstraction
├── vector_store.py         # Vector DB abstraction
├── rag.py                  # RAG pipeline
├── reasoning.py            # Drop-off reasoning engine
├── nudges.py               # Nudge generator
├── orchestrator.py         # Chat orchestrator
├── guardrails.py           # Safety & compliance
├── evaluation.py           # Evaluation framework
├── utils.py                # Helper utilities
├── requirements.txt        # Dependencies
├── test_cases.json         # Sample test cases
├── data/
│   └── context.txt         # Knowledge base
└── docs/
    ├── architecture.md     # This document
    └── fine_tuning_design.md
```

---

## Running the Application

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows: .\venv\Scripts\Activate
# Mac/Linux: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the server
uvicorn main:app --reload

# Access API docs at http://localhost:8000/docs
```

---

## Example Curl Commands

```bash
# Predict reason
curl -X POST http://localhost:8000/predict_reason \
  -H "Content-Type: application/json" \
  -d '{"user_state": {"user_id": "A937272", "stage_dropped": "vkyc", "timestamp": "2025-03-14T23:22:00Z", "error_code_history": ["VKYC_NOT_AVAILABLE"]}, "query": "Why did my verification fail?"}'

# Generate nudges
curl -X POST http://localhost:8000/nudge_user \
  -H "Content-Type: application/json" \
  -d '{"user_state": {"user_id": "A937272", "stage_dropped": "vkyc", "language": "hi"}, "reason": {"predicted_drop_reason": "VKYC timing", "explanation": "Outside hours", "steps_to_fix": ["Retry 9am-11pm"], "confidence_score": 0.8, "citations": []}}'

# Full chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_state": {"user_id": "A937272", "stage_dropped": "vkyc", "timestamp": "2025-03-14T23:22:00Z", "error_code_history": ["VKYC_NOT_AVAILABLE"]}, "query": "Why was my KYC rejected?"}'
```
