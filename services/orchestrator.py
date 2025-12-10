"""
Chat Orchestrator.

This module orchestrates the full chat flow, combining:
- RAG retrieval
- Drop-off reasoning
- Nudge generation
- Final message composition

It's the brain behind the /chat endpoint.
"""

from typing import Optional, List, Tuple, Dict

from core.models import (
    UserState, 
    ChatResponse, 
    ReasonResult, 
    NudgeSet, 
    DebugInfo,
    Document
)
from services.llm_client import LLMClient
from services.rag import RAGPipeline
from services.reasoning import DropOffReasoningEngine
from services.nudges import NudgeGenerator
from services.guardrails import GuardrailLayer


class ChatOrchestrator:
    """
    Orchestrates the complete chat response generation.
    
    Combines all components to produce a unified, user-friendly response
    with appropriate fallbacks for low-confidence scenarios.
    """
    
    # Confidence threshold below which we use fallback
    CONFIDENCE_THRESHOLD = 0.6
    
    # Fallback message for low confidence
    FALLBACK_MESSAGE = (
        "I'm not fully sure what went wrong from the available data. "
        "Please try again later or contact support for assistance."
    )
    
    def __init__(
        self,
        llm_client: LLMClient,
        rag_pipeline: RAGPipeline,
        reasoning_engine: Optional[DropOffReasoningEngine] = None,
        nudge_generator: Optional[NudgeGenerator] = None,
        guardrails: Optional[GuardrailLayer] = None
    ):
        """
        Initialize the orchestrator with all required components.
        
        Args:
            llm_client: LLM client for text generation
            rag_pipeline: RAG pipeline for document retrieval
            reasoning_engine: Optional pre-configured reasoning engine
            nudge_generator: Optional pre-configured nudge generator
            guardrails: Optional pre-configured guardrail layer
        """
        self.llm_client = llm_client
        self.rag_pipeline = rag_pipeline
        
        # Create engines if not provided
        self.reasoning_engine = reasoning_engine or DropOffReasoningEngine(
            llm_client=llm_client,
            rag_pipeline=rag_pipeline
        )
        self.nudge_generator = nudge_generator or NudgeGenerator(
            llm_client=llm_client
        )
        self.guardrails = guardrails or GuardrailLayer()
    
    def handle_chat(
        self,
        user_state: UserState,
        query: Optional[str] = None,
        history: List[Dict[str, str]] = None
    ) -> ChatResponse:
        """
        Handle a complete chat request.
        
        This is the main entry point that:
        1. Retrieves relevant context via RAG
        2. Generates reasoning for the drop-off
        3. Creates nudges for the user
        4. Composes a final user message (history-aware)
        5. Handles low-confidence fallbacks
        6. Applies guardrails
        
        Args:
            user_state: The user's funnel state
            query: Optional user query
            history: Optional conversation history
            
        Returns:
            Complete ChatResponse with all fields populated
        """
        # Step 1: Get reasoning result
        reason_result = self.reasoning_engine.predict_reason(
            user_state=user_state,
            query=query
        )
        
        # Step 2: Get retrieved chunks for debug info
        retrieved_docs = self.rag_pipeline.retrieve_relevant_chunks(
            query=query or user_state.stage_dropped,
            user_state=user_state,
            k=5
        )
        
        # Calculate RAG confidence
        rag_confidence = self._calculate_rag_confidence(retrieved_docs)
        
        # Step 3: Check if we should use fallback
        use_fallback = (
            reason_result.confidence_score < self.CONFIDENCE_THRESHOLD or
            rag_confidence < 0.3
        )
        
        # Step 4: Generate nudges (even for fallback, but with generic content)
        if use_fallback:
            nudges = self._generate_fallback_nudges(user_state)
            user_message = self.FALLBACK_MESSAGE
        else:
            nudge_result = self.nudge_generator.generate_nudges(
                user_state=user_state,
                reason=reason_result
            )
            nudges = nudge_result.nudges
            
            # Step 5: Compose final user message
            user_message = self._compose_user_message(
                user_state=user_state,
                reason=reason_result,
                nudges=nudges,
                history=history,
                query=query
            )
        
        # Step 6: Build debug info
        debug_info = DebugInfo(
            retrieved_chunks=[doc.id for doc, _ in retrieved_docs],
            rag_confidence=rag_confidence
        )
        
        # Step 7: Generate retry CTA link based on stage
        retry_cta_link = self._generate_retry_link(user_state.stage_dropped)
        
        # Step 8: Apply Guardrails
        # Sanitize user message
        user_message, warnings = self.guardrails.check_and_sanitize(user_message)
        
        # Sanitize nudges
        nudges.explanatory, _ = self.guardrails.check_and_sanitize(nudges.explanatory)
        nudges.cta, _ = self.guardrails.check_and_sanitize(nudges.cta)
        nudges.empathetic, _ = self.guardrails.check_and_sanitize(nudges.empathetic)
        
        # Step 9: Assemble final response
        return ChatResponse(
            predicted_drop_reason=reason_result.predicted_drop_reason,
            secondary_reasons=reason_result.secondary_reasons,
            explanation=reason_result.explanation,
            steps_to_fix=reason_result.steps_to_fix,
            nudges=nudges,
            citations=reason_result.citations,
            confidence_score=reason_result.confidence_score,
            user_message=user_message,
            retry_cta_link=retry_cta_link,
            language_used=user_state.language or "en",
            fallback_used=use_fallback,
            hallucination_flag=False,  # We don't hallucinate with fallback logic
            debug=debug_info
        )
    
    def _generate_retry_link(self, stage: str) -> str:
        """
        Generate a deep link for retry CTA based on the stage.
        
        Args:
            stage: The funnel stage that user dropped off at
            
        Returns:
            Deep link URL for retry button
        """
        stage_lower = stage.lower() if stage else "verification"
        
        # Map stages to deep links
        stage_links = {
            "vkyc": "app://jupiter/retry/vkyc",
            "ekyc": "app://jupiter/retry/ekyc",
            "otp": "app://jupiter/retry/otp",
            "payment": "app://jupiter/retry/payment",
            "kyc": "app://jupiter/retry/kyc",
        }
        
        # Find matching stage
        for key, link in stage_links.items():
            if key in stage_lower:
                return link
        
        return "app://jupiter/retry/verification"

    
    def _calculate_rag_confidence(
        self, 
        retrieved_docs: List[Tuple[Document, float]]
    ) -> float:
        """
        Calculate confidence based on RAG retrieval quality.
        
        Args:
            retrieved_docs: List of (Document, score) tuples
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        if not retrieved_docs:
            return 0.0
        
        # Use top result score as base
        top_score = retrieved_docs[0][1] if retrieved_docs else 0.0
        
        # Normalize (assuming scores are already 0-1 from hybrid search)
        confidence = min(max(top_score, 0.0), 1.0)
        
        # Boost if we have multiple good results
        if len(retrieved_docs) >= 3:
            avg_top3 = sum(score for _, score in retrieved_docs[:3]) / 3
            confidence = (confidence + avg_top3) / 2
        
        return confidence
    
    def _generate_fallback_nudges(self, user_state: UserState) -> NudgeSet:
        """
        Generate safe, generic nudges for low-confidence scenarios.
        
        Args:
            user_state: User state for context
            
        Returns:
            Generic NudgeSet that doesn't make specific claims
        """
        stage = user_state.stage_dropped or "verification"
        
        return NudgeSet(
            explanatory=(
                f"We noticed an issue during your {stage} process. "
                "This could be due to a temporary technical issue. "
                "Please try again, and if the problem persists, contact support."
            ),
            cta=f"Retry your {stage} or contact support for help.",
            empathetic=(
                "We understand this is frustrating, and we apologize for the inconvenience. "
                "Technical issues happen sometimes, and we're here to help you through it."
            )
        )
    
    def _compose_user_message(
        self,
        user_state: UserState,
        reason: ReasonResult,
        nudges: NudgeSet,
        history: Optional[List[Dict[str, str]]] = None,
        query: Optional[str] = None
    ) -> str:
        """
        Compose the final user-facing message.
        
        Combines explanation with actionable next steps in a friendly tone.
        
        Args:
            user_state: User state context
            reason: Reasoning result
            nudges: Generated nudges
            history: Optional conversation history
            query: Optional user query
            
        Returns:
            Final user message string
        """
        # Build prompt for final message composition
        steps_text = ""
        if reason.steps_to_fix:
            steps_text = "Steps: " + ", ".join(reason.steps_to_fix[:2])
            
        # Format history if present
        history_text = ""
        if history:
            history_text = "\nConversation History:\n"
            for msg in history[-5:]:  # Include last 5 messages
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                history_text += f"{role}: {content}\n"
        
        # Include current query if present
        query_text = f"\nUser Query: {query}" if query else ""
        
        prompt = f"""
Create a final user message combining these elements:

Stage: {user_state.stage_dropped}
Issue: {reason.predicted_drop_reason}
{steps_text}
{history_text}{query_text}

Guidelines:
- Keep it to 2-3 sentences
- Be clear and simple
- Don't blame the user
- Include the key action they should take
- Be friendly and helpful
- If the user asks a specific question in the query, answer it directly while keeping context.

Context from explanatory nudge: {nudges.explanatory}

Generate only the final user message. Do not use quotes.
"""
        
        message = self.llm_client.generate(prompt.strip(), max_tokens=512)
        
        # Ensure message isn't empty
        if not message or len(message.strip()) < 10:
            message = nudges.explanatory
        
        return message
    
    def predict_reason_only(
        self,
        user_state: UserState,
        query: Optional[str] = None
    ) -> ReasonResult:
        """
        Get just the reasoning result without full chat response.
        
        This is used by the /predict_reason endpoint.
        
        Args:
            user_state: User funnel state
            query: Optional user query
            
        Returns:
            ReasonResult with prediction and explanation
        """
        return self.reasoning_engine.predict_reason(
            user_state=user_state,
            query=query
        )
    
    def generate_nudges_only(
        self,
        user_state: UserState,
        reason: ReasonResult
    ) -> NudgeSet:
        """
        Generate just the nudges without full chat response.
        
        This is used by the /nudge_user endpoint.
        
        Args:
            user_state: User state
            reason: Pre-computed reasoning result
            
        Returns:
            NudgeSet with all three nudge styles
        """
        nudge_result = self.nudge_generator.generate_nudges(
            user_state=user_state,
            reason=reason
        )
        return nudge_result.nudges
