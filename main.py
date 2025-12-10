"""
Funnel Drop Chatbot API

A FastAPI backend for fintech onboarding funnel drop-off recovery.

To run the server:
    uvicorn main:app --reload

To test:
    # POST /predict_reason
    curl -X POST http://localhost:8000/predict_reason \
      -H "Content-Type: application/json" \
      -d '{"user_state": {"user_id": "A937272", "stage_dropped": "vkyc", "error_code_history": ["VKYC_NOT_AVAILABLE"]}, "query": "Why did my verification fail?"}'

    # POST /nudge_user
    curl -X POST http://localhost:8000/nudge_user \
      -H "Content-Type: application/json" \
      -d '{"user_state": {"user_id": "A937272", "stage_dropped": "vkyc"}, "reason": {"predicted_drop_reason": "VKYC timing issue", "explanation": "VKYC outside hours", "steps_to_fix": ["Retry 9am-11pm"], "confidence_score": 0.8, "citations": []}}'

    # POST /chat
    curl -X POST http://localhost:8000/chat \
      -H "Content-Type: application/json" \
      -d '{"user_state": {"user_id": "A937272", "stage_dropped": "vkyc", "timestamp": "2025-03-14T10:22:00Z", "error_code_history": ["VKYC_NOT_AVAILABLE"]}, "query": "Why was my KYC rejected?"}'

Architecture:
    This application uses a modular, pluggable architecture:
    
    - LLM: Swap by replacing DummyLLMClient with OpenAIClient/ClaudeClient
    - VectorDB: Swap by replacing InMemoryVectorStore with PineconeVectorStore
    - Embeddings: Swap by replacing DummyEmbeddingClient with OpenAIEmbeddingClient
    
    All business logic (reasoning, nudges, orchestration) depends only on
    abstract interfaces, not concrete implementations.
"""

from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Load environment variables from .env file
load_dotenv()

# Import models
from core.models import (
    PredictReasonRequest,
    PredictReasonResponse,
    NudgeUserRequest,
    NudgeUserResponse,
    ChatRequest,
    ChatResponse,
    ReasonResult
)

# Import implementations
from services.llm_client import LLMClient, get_llm_client
from services.embeddings import DummyEmbeddingClient
from services.vector_store.vector_store import InMemoryVectorStore
from services.rag import RAGPipeline, load_context_file, chunk_text_to_documents
from services.reasoning import DropOffReasoningEngine
from services.nudges import NudgeGenerator
from services.orchestrator import ChatOrchestrator


# =============================================================================
# DEPENDENCY INJECTION / CONFIGURATION
# =============================================================================

# Use get_llm_client() to automatically use Gemini if GEMINI_API_KEY is set,
# otherwise fall back to DummyLLMClient
llm_client: LLMClient = get_llm_client()

# To swap embedding providers, replace this:
# from your_embedding_module import OpenAIEmbeddingClient
embedding_client = DummyEmbeddingClient(dimension=128)

# To swap vector stores, replace this:
# from your_vectordb_module import PineconeVectorStore
vector_store = InMemoryVectorStore()

# Global pipeline and orchestrator (initialized on startup)
rag_pipeline: RAGPipeline = None
chat_orchestrator: ChatOrchestrator = None


def initialize_components():
    """Initialize all components and build indexes."""
    global rag_pipeline, chat_orchestrator
    
    print("Initializing Funnel Drop Chatbot components...")
    
    # Create RAG pipeline
    rag_pipeline = RAGPipeline(
        embedding_client=embedding_client,
        vector_store=vector_store,
        alpha=0.6,   # Semantic search weight
        beta=0.3,    # Keyword search weight
        metadata_boost=0.1  # Metadata matching weight
    )
    
    # Load and index documents
    try:
        context_text = load_context_file("./data/context.txt")
        documents = chunk_text_to_documents(context_text)
        rag_pipeline.build_indexes(documents, show_progress=True)
    except Exception as e:
        print(f"Warning: Error loading context file: {e}")
        print("Using fallback context...")
        from services.rag import _get_fallback_context
        context_text = _get_fallback_context()
        documents = chunk_text_to_documents(context_text)
        rag_pipeline.build_indexes(documents, show_progress=True)
    
    # Create orchestrator (which creates reasoning engine and nudge generator)
    chat_orchestrator = ChatOrchestrator(
        llm_client=llm_client,
        rag_pipeline=rag_pipeline
    )
    
    print("Components initialized successfully!")


# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan handler for startup and shutdown."""
    # Startup
    initialize_components()
    yield
    # Shutdown (cleanup if needed)
    print("Shutting down...")


app = FastAPI(
    title="Funnel Drop Chatbot API",
    description=(
        "A GenAI-powered chatbot for fintech onboarding funnel drop-off recovery. "
        "Helps users understand why their verification failed and how to fix it."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Funnel Drop Chatbot API",
        "version": "1.0.0",
        "endpoints": [
            {"path": "/predict_reason", "method": "POST"},
            {"path": "/nudge_user", "method": "POST"},
            {"path": "/chat", "method": "POST"},
            {"path": "/health", "method": "GET"},
        ]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "rag_indexed": rag_pipeline is not None,
        "document_count": len(rag_pipeline.get_all_documents()) if rag_pipeline else 0
    }


@app.post("/predict_reason", response_model=PredictReasonResponse)
async def predict_reason(request: PredictReasonRequest) -> PredictReasonResponse:
    """
    Predict the reason for user drop-off.
    
    Analyzes the user's funnel state and optional query to determine
    why they dropped off and provide an explanation.
    
    Request:
    - user_state: Object containing user_id, stage_dropped, error_code_history, etc.
    - query: Optional user question (e.g., "Why was my KYC rejected?")
    
    Response:
    - predicted_drop_reason: Primary reason for the drop-off
    - secondary_reasons: Other possible reasons
    - explanation: Detailed explanation
    - confidence_score: Confidence in the prediction (0.0-1.0)
    - citations: Document chunk IDs supporting the reasoning
    - raw_signals: Debug data showing signals used
    """
    try:
        if chat_orchestrator is None:
            raise HTTPException(status_code=503, detail="Service not initialized")
        
        reason_result = chat_orchestrator.predict_reason_only(
            user_state=request.user_state,
            query=request.query
        )
        
        return PredictReasonResponse(
            predicted_drop_reason=reason_result.predicted_drop_reason,
            secondary_reasons=reason_result.secondary_reasons,
            explanation=reason_result.explanation,
            confidence_score=reason_result.confidence_score,
            citations=reason_result.citations,
            raw_signals=reason_result.raw_signals
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/nudge_user", response_model=NudgeUserResponse)
async def nudge_user(request: NudgeUserRequest) -> NudgeUserResponse:
    """
    Generate user-facing nudge messages.
    
    Takes a pre-computed reasoning result and generates three styles
    of nudge messages to help the user.
    
    Request:
    - user_state: User context
    - reason: Pre-computed reasoning result with predicted_drop_reason,
              explanation, steps_to_fix, confidence_score, citations
    
    Response:
    - nudges: Object with explanatory, cta, and empathetic message styles
    - citations: Document IDs used for the nudges
    """
    try:
        if chat_orchestrator is None:
            raise HTTPException(status_code=503, detail="Service not initialized")
        
        nudges = chat_orchestrator.generate_nudges_only(
            user_state=request.user_state,
            reason=request.reason
        )
        
        return NudgeUserResponse(
            nudges=nudges,
            citations=request.reason.citations[:2]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Full chatbot endpoint for drop-off recovery.
    
    This is the main endpoint that combines:
    - RAG retrieval for context
    - Drop-off reasoning
    - Nudge generation
    - Final message composition
    
    It handles low-confidence scenarios gracefully with fallback messages.
    
    Request:
    - user_state: User's funnel state (user_id, stage_dropped, timestamp, 
                  error_code_history, device, language)
    - query: Optional user question
    
    Response:
    - predicted_drop_reason: Primary reason
    - secondary_reasons: Other possible reasons
    - explanation: Technical explanation
    - steps_to_fix: Actionable steps for the user
    - nudges: Three styles of messages (explanatory, cta, empathetic)
    - citations: Supporting document IDs
    - confidence_score: Prediction confidence
    - user_message: Final polished message for the user
    - language_used: Language of the response
    - fallback_used: Whether a generic fallback was used
    - hallucination_flag: Whether potential hallucination was detected
    - debug: Debug info with retrieved chunks and RAG confidence
    """
    try:
        if chat_orchestrator is None:
            raise HTTPException(status_code=503, detail="Service not initialized")
        
        return chat_orchestrator.handle_chat(
            user_state=request.user_state,
            query=request.query
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
