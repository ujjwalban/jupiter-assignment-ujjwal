"""
Pydantic models for the Funnel Drop Chatbot API.

This module defines all request/response schemas and internal data structures
used across the application.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


# =============================================================================
# INTERNAL DATA MODELS
# =============================================================================

class Document(BaseModel):
    """
    Represents a chunk of text from the knowledge base.
    
    Used for RAG retrieval with semantic and keyword search.
    """
    id: str = Field(..., description="Stable unique identifier for the chunk, e.g. 'chunk_vkyc_timing'")
    text: str = Field(..., description="The actual text content of this chunk")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata like stage_type, topic, dropoff_stage, persona"
    )


class UserState(BaseModel):
    """
    Represents the system-side knowledge about a user's funnel state.
    
    This is the primary input containing funnel drop-off signals.
    """
    user_id: str = Field(..., description="Unique identifier for the user")
    stage_dropped: str = Field(
        ..., 
        description="The funnel stage where user dropped off (e.g., 'ekyc', 'vkyc', 'otp', 'payment')"
    )
    timestamp: Optional[str] = Field(
        None, 
        description="ISO timestamp of when the drop-off occurred"
    )
    error_code_history: Optional[List[str]] = Field(
        default_factory=list,
        description="List of error codes encountered during the session"
    )
    device: Optional[str] = Field(None, description="Device type (e.g., 'Android', 'iOS', 'Web')")
    language: Optional[str] = Field("en", description="User's preferred language code")


class ReasonResult(BaseModel):
    """
    Output of the DropOffReasoningEngine.
    
    Contains the predicted reason for drop-off with supporting evidence.
    """
    predicted_drop_reason: str = Field(..., description="Primary predicted reason for the drop-off")
    secondary_reasons: List[str] = Field(
        default_factory=list,
        description="Additional possible reasons, ordered by likelihood"
    )
    explanation: str = Field(..., description="Internal explanation of what probably happened")
    steps_to_fix: List[str] = Field(
        default_factory=list,
        description="Recommended steps for the user to resolve the issue"
    )
    confidence_score: float = Field(
        ..., 
        ge=0.0, 
        le=1.0, 
        description="Confidence in the prediction (0.0 to 1.0)"
    )
    citations: List[str] = Field(
        default_factory=list,
        description="List of chunk IDs from the knowledge base that support this reasoning"
    )
    raw_signals: Dict[str, Any] = Field(
        default_factory=dict,
        description="Raw data signals used for reasoning (for debugging)"
    )


class NudgeSet(BaseModel):
    """
    Three styles of user-facing nudge messages.
    """
    explanatory: str = Field(
        ..., 
        description="Explains what went wrong and how to fix it (2-4 lines)"
    )
    cta: str = Field(..., description="Short action-focused call-to-action message")
    empathetic: str = Field(
        ..., 
        description="Emotionally sensitive, non-blaming, reassuring message"
    )


class NudgeResult(BaseModel):
    """
    Output of the NudgeGenerator.
    """
    nudges: NudgeSet
    citations: List[str] = Field(
        default_factory=list,
        description="Chunk IDs used to generate these nudges"
    )


class DebugInfo(BaseModel):
    """
    Debug information for the chat response.
    """
    retrieved_chunks: List[str] = Field(
        default_factory=list,
        description="IDs of chunks retrieved during RAG"
    )
    rag_confidence: float = Field(
        0.0, 
        ge=0.0, 
        le=1.0,
        description="Confidence score from RAG retrieval"
    )


# =============================================================================
# API REQUEST MODELS
# =============================================================================

class PredictReasonRequest(BaseModel):
    """
    Request model for POST /predict_reason endpoint.
    """
    user_state: UserState
    query: Optional[str] = Field(
        None,
        description="Optional user query (e.g., 'Why was my KYC rejected?')"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "user_state": {
                    "user_id": "A937272",
                    "stage_dropped": "vkyc",
                    "timestamp": "2025-03-14T10:22:00Z",
                    "error_code_history": ["VKYC_NOT_AVAILABLE"],
                    "device": "Android",
                    "language": "en"
                },
                "query": "Why was my verification not going through last night?"
            }
        }


class NudgeUserRequest(BaseModel):
    """
    Request model for POST /nudge_user endpoint.
    """
    user_state: UserState
    reason: ReasonResult

    class Config:
        json_schema_extra = {
            "example": {
                "user_state": {
                    "user_id": "A937272",
                    "stage_dropped": "vkyc",
                    "language": "en"
                },
                "reason": {
                    "predicted_drop_reason": "VKYC attempted outside available hours",
                    "explanation": "VKYC is available only during specific hours.",
                    "steps_to_fix": [
                        "Retry VKYC between 9am and 11pm",
                        "Prefer 12pm-6pm for best availability"
                    ],
                    "confidence_score": 0.86,
                    "citations": ["chunk_vkyc_timing"]
                }
            }
        }


class ChatRequest(BaseModel):
    """
    Request model for POST /chat endpoint.
    """
    user_state: UserState
    query: Optional[str] = Field(
        None,
        description="Optional user query for chatbot-style help"
    )
    history: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Conversation history (e.g. [{'role': 'user', 'content': '...'}])"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "user_state": {
                    "user_id": "A937272",
                    "stage_dropped": "vkyc",
                    "timestamp": "2025-03-14T10:22:00Z",
                    "error_code_history": ["VKYC_NOT_AVAILABLE"],
                    "device": "Android",
                    "language": "en"
                },
                "query": "Why was my KYC rejected?",
                "history": [
                    {"role": "user", "content": "Hi, I need help."},
                    {"role": "assistant", "content": "Sure, what seems to be the problem?"}
                ]
            }
        }


# =============================================================================
# API RESPONSE MODELS
# =============================================================================

class PredictReasonResponse(BaseModel):
    """
    Response model for POST /predict_reason endpoint.
    """
    predicted_drop_reason: str
    secondary_reasons: List[str] = Field(default_factory=list)
    explanation: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    citations: List[str] = Field(default_factory=list)
    raw_signals: Dict[str, Any] = Field(default_factory=dict)


class NudgeUserResponse(BaseModel):
    """
    Response model for POST /nudge_user endpoint.
    """
    nudges: NudgeSet
    citations: List[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """
    Response model for POST /chat endpoint.
    
    This is the complete orchestrated response combining reasoning,
    nudges, and final user message.
    """
    predicted_drop_reason: str
    secondary_reasons: List[str] = Field(default_factory=list)
    explanation: str
    steps_to_fix: List[str] = Field(default_factory=list)
    nudges: NudgeSet
    citations: List[str] = Field(default_factory=list)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    user_message: str = Field(..., description="Final message to show to the user")
    retry_cta_link: str = Field(
        "",
        description="Deep link for retry CTA button (e.g., 'app://retry/ekyc')"
    )
    language_used: str = Field("en")
    fallback_used: bool = Field(False, description="True if fallback to generic message was used")
    hallucination_flag: bool = Field(False, description="True if potential hallucination detected")
    debug: DebugInfo = Field(default_factory=DebugInfo)

