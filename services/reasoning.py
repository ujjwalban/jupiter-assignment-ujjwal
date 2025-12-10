"""
Drop-Off Reasoning Engine.

This module analyzes user state and RAG results to predict
why a user dropped off during the onboarding funnel.
"""

from typing import Optional, List, Dict, Any

from core.models import UserState, ReasonResult, Document
from services.llm_client import LLMClient
from services.rag import RAGPipeline
from core.utils import (
    get_time_of_day_bucket, 
    is_within_vkyc_hours,
    normalize_stage_name,
    extract_error_type,
    calculate_confidence_boost
)


class DropOffReasoningEngine:
    """
    Engine for analyzing and predicting drop-off reasons.
    
    Uses a combination of:
    - Rule-based pattern matching (error codes, timing)
    - RAG retrieval for contextual information
    - LLM for natural language explanation
    """
    
    def __init__(
        self,
        llm_client: LLMClient,
        rag_pipeline: RAGPipeline
    ):
        """
        Initialize the reasoning engine.
        
        Args:
            llm_client: LLM client for generating explanations
            rag_pipeline: RAG pipeline for document retrieval
        """
        self.llm_client = llm_client
        self.rag_pipeline = rag_pipeline
    
    def predict_reason(
        self,
        user_state: UserState,
        query: Optional[str] = None
    ) -> ReasonResult:
        """
        Predict the reason for user drop-off.
        
        Args:
            user_state: The user's funnel state
            query: Optional user query for additional context
            
        Returns:
            ReasonResult with prediction, explanation, and citations
        """
        # Normalize stage
        normalized_stage = normalize_stage_name(user_state.stage_dropped)
        
        # Extract time context
        time_bucket = get_time_of_day_bucket(user_state.timestamp)
        within_vkyc_hours = is_within_vkyc_hours(user_state.timestamp)
        
        # Analyze error codes
        error_analysis = self._analyze_error_codes(user_state.error_code_history)
        
        # Retrieve relevant documents
        retrieved_docs = self.rag_pipeline.retrieve_relevant_chunks(
            query=query or user_state.stage_dropped,
            user_state=user_state,
            k=5
        )
        
        # Build raw signals for debugging
        raw_signals = {
            "stage_dropped": user_state.stage_dropped,
            "normalized_stage": normalized_stage,
            "error_code_history": user_state.error_code_history or [],
            "time_of_day_bucket": time_bucket,
            "within_vkyc_hours": within_vkyc_hours,
            "device": user_state.device,
            "error_analysis": error_analysis
        }
        
        # Determine primary reason using rules + RAG
        predicted_reason, secondary_reasons = self._determine_reasons(
            normalized_stage=normalized_stage,
            error_analysis=error_analysis,
            time_bucket=time_bucket,
            within_vkyc_hours=within_vkyc_hours,
            retrieved_docs=retrieved_docs,
            query=query
        )
        
        # Generate explanation using LLM
        explanation = self._generate_explanation(
            predicted_reason=predicted_reason,
            user_state=user_state,
            raw_signals=raw_signals,
            retrieved_docs=retrieved_docs
        )
        
        # Generate steps to fix
        steps_to_fix = self._generate_steps_to_fix(
            predicted_reason=predicted_reason,
            normalized_stage=normalized_stage,
            retrieved_docs=retrieved_docs
        )
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            has_rag_results=len(retrieved_docs) > 0,
            error_codes_matched=bool(error_analysis.get("matched_patterns")),
            stage_matched=normalized_stage in ["vkyc", "ekyc", "otp", "payment"],
            timing_relevant=(
                normalized_stage == "vkyc" and not within_vkyc_hours
            )
        )
        
        # Extract citations
        citations = [doc.id for doc, _ in retrieved_docs[:3]]
        
        return ReasonResult(
            predicted_drop_reason=predicted_reason,
            secondary_reasons=secondary_reasons,
            explanation=explanation,
            steps_to_fix=steps_to_fix,
            confidence_score=confidence,
            citations=citations,
            raw_signals=raw_signals
        )
    
    def _analyze_error_codes(
        self, 
        error_codes: Optional[List[str]]
    ) -> Dict[str, Any]:
        """
        Analyze error codes to extract patterns and categories.
        
        Args:
            error_codes: List of error codes from user session
            
        Returns:
            Analysis dict with categories and matched patterns
        """
        if not error_codes:
            return {
                "categories": [],
                "matched_patterns": [],
                "primary_category": None
            }
        
        categories = []
        matched_patterns = []
        
        for code in error_codes:
            error_type = extract_error_type(code)
            categories.append(error_type)
            
            # Check for specific known patterns
            code_upper = code.upper()
            if "VKYC_NOT_AVAILABLE" in code_upper:
                matched_patterns.append("vkyc_timing")
            elif "QUEUE" in code_upper:
                matched_patterns.append("queue_issue")
            elif "CONNECTION" in code_upper or "NETWORK" in code_upper:
                matched_patterns.append("connectivity")
            elif "EXPIRED" in code_upper or "TIMEOUT" in code_upper:
                matched_patterns.append("timeout")
            elif "MISMATCH" in code_upper or "INVALID" in code_upper:
                matched_patterns.append("validation")
        
        # Determine primary category
        primary_category = None
        if categories:
            from collections import Counter
            category_counts = Counter(categories)
            primary_category = category_counts.most_common(1)[0][0]
        
        return {
            "categories": list(set(categories)),
            "matched_patterns": list(set(matched_patterns)),
            "primary_category": primary_category
        }
    
    def _determine_reasons(
        self,
        normalized_stage: str,
        error_analysis: Dict[str, Any],
        time_bucket: str,
        within_vkyc_hours: bool,
        retrieved_docs: List[tuple],
        query: Optional[str]
    ) -> tuple:
        """
        Determine primary and secondary drop-off reasons.
        
        Uses rule-based logic with RAG augmentation.
        
        Returns:
            (primary_reason, list_of_secondary_reasons)
        """
        primary_reason = "Unknown issue during onboarding"
        secondary_reasons = []
        
        matched_patterns = error_analysis.get("matched_patterns", [])
        primary_category = error_analysis.get("primary_category")
        
        # VKYC-specific rules
        if normalized_stage == "vkyc":
            if "vkyc_timing" in matched_patterns or not within_vkyc_hours:
                primary_reason = "VKYC attempted outside available hours"
                secondary_reasons.append("Temporary VKYC queue unavailability")
            elif "queue_issue" in matched_patterns:
                primary_reason = "VKYC queue full or agents unavailable"
                secondary_reasons.append("High traffic period")
            elif "connectivity" in matched_patterns:
                primary_reason = "Network connectivity issues during VKYC"
                secondary_reasons.append("Unstable internet connection")
            else:
                primary_reason = "VKYC verification could not be completed"
                secondary_reasons.append("Technical issues during video call")
        
        # eKYC-specific rules
        elif normalized_stage == "ekyc":
            if "validation" in matched_patterns:
                primary_reason = "Document validation failed"
                secondary_reasons.append("Information mismatch between documents")
            else:
                primary_reason = "eKYC document verification failed"
                secondary_reasons.append("Document quality or readability issues")
        
        # OTP-specific rules
        elif normalized_stage == "otp":
            if "timeout" in matched_patterns:
                primary_reason = "OTP expired before entry"
                secondary_reasons.append("Network delay in OTP delivery")
            elif primary_category == "limit":
                primary_reason = "OTP request limit exceeded"
                secondary_reasons.append("Cooldown period required")
            else:
                primary_reason = "OTP verification failed"
                secondary_reasons.append("Incorrect OTP or delivery issues")
        
        # Payment-specific rules
        elif normalized_stage == "payment":
            if primary_category == "rejection":
                primary_reason = "Payment declined by bank"
                secondary_reasons.append("Insufficient funds or bank restrictions")
            else:
                primary_reason = "Payment could not be processed"
                secondary_reasons.append("Transaction timeout or technical error")
        
        # If we have RAG results, try to enrich the reasoning
        if retrieved_docs and not secondary_reasons:
            for doc, score in retrieved_docs[:2]:
                doc_topic = doc.metadata.get("topic", "")
                if doc_topic == "errors":
                    reason_text = "See documentation for common errors"
                    if reason_text not in secondary_reasons:
                        secondary_reasons.append(reason_text)
        
        return primary_reason, secondary_reasons[:2]  # Limit to 2 secondary reasons
    
    def _generate_explanation(
        self,
        predicted_reason: str,
        user_state: UserState,
        raw_signals: Dict[str, Any],
        retrieved_docs: List[tuple]
    ) -> str:
        """
        Generate a natural language explanation using LLM.
        
        Args:
            predicted_reason: The predicted drop-off reason
            user_state: User state context
            raw_signals: Raw analysis signals
            retrieved_docs: Retrieved RAG documents
            
        Returns:
            Human-readable explanation string
        """
        # Build context from RAG results
        rag_context = ""
        if retrieved_docs:
            rag_context = "\n\nRelevant documentation:\n"
            for doc, score in retrieved_docs[:2]:
                rag_context += f"- {doc.text[:200]}...\n"
        
        prompt = f"""
Explain why a user dropped off during {user_state.stage_dropped} verification.

Predicted reason: {predicted_reason}
Error codes: {raw_signals.get('error_code_history', [])}
Time of day: {raw_signals.get('time_of_day_bucket', 'unknown')}
{rag_context}

Provide a brief, technical explanation (2-3 sentences) of what probably happened.
Focus on the most likely cause based on the error codes and timing.
"""
        
        return self.llm_client.generate(prompt.strip())
    
    def _generate_steps_to_fix(
        self,
        predicted_reason: str,
        normalized_stage: str,
        retrieved_docs: List[tuple]
    ) -> List[str]:
        """
        Generate steps to fix the issue.
        
        Args:
            predicted_reason: The predicted reason
            normalized_stage: The normalized stage name
            retrieved_docs: Retrieved RAG documents
            
        Returns:
            List of step strings
        """
        # Build context from troubleshooting docs
        troubleshooting_context = ""
        for doc, score in retrieved_docs:
            if doc.metadata.get("topic") == "troubleshooting":
                troubleshooting_context = doc.text[:500]
                break
        
        prompt = f"""
For a {normalized_stage} issue with reason: {predicted_reason}

{troubleshooting_context}

Generate 3-4 clear steps the user can take to fix this issue.
Format as a numbered list (1., 2., 3.).
Do NOT include any introductory text like "Here are the steps".
Start directly with step 1.
"""
        
        response = self.llm_client.generate(prompt.strip(), max_tokens=2048)
        
        # Parse response into list
        steps = []
        for line in response.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
                
            # Remove numbering and bullets
            import re
            # Matches "1.", "1)", "-", "*", "**" at start
            cleaned = re.sub(r'^(\d+[\.\)]|\-|\*+)\s*', '', line)
            
            # Filter out conversational filler if it slipped through
            if cleaned and not cleaned.lower().startswith("here are"):
                steps.append(cleaned)
        
        # Ensure we have at least some steps
        if not steps:
            steps = [
                f"Retry the {normalized_stage} process",
                "Ensure stable internet connection",
                "Contact support if issue persists"
            ]
        
        return steps[:4]
    
    def _calculate_confidence(
        self,
        has_rag_results: bool,
        error_codes_matched: bool,
        stage_matched: bool,
        timing_relevant: bool
    ) -> float:
        """
        Calculate confidence score for the prediction.
        
        Args:
            has_rag_results: Whether RAG returned results
            error_codes_matched: Whether error codes matched patterns
            stage_matched: Whether stage is recognized
            timing_relevant: Whether timing was a factor
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        return calculate_confidence_boost(
            has_rag_results=has_rag_results,
            error_codes_matched=error_codes_matched,
            stage_matched=stage_matched,
            timing_relevant=timing_relevant
        )
