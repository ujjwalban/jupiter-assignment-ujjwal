"""
Guardrails Module.

This module provides safety and compliance guardrails for the chatbot:
- Financial advice prevention
- Compliance-friendly text
- Content safety checks
- Response sanitization
"""

import re
from typing import List, Tuple


class GuardrailLayer:
    """
    Guardrail layer to ensure chatbot responses are safe and compliant.
    
    Features:
    - Blocks financial advice
    - Removes promissory language
    - Ensures compliance-friendly messaging
    - Detects and flags potentially problematic content
    """
    
    # Patterns that indicate financial advice (BLOCKED)
    FINANCIAL_ADVICE_PATTERNS = [
        r'\b(invest|investment|stock|mutual fund|trading)\b',
        r'\b(guaranteed return|profit|interest rate)\b',
        r'\b(you (should|must) (buy|sell|invest))\b',
        r'\b(loan approval|credit (score|limit))\b',
        r'\b(best (investment|scheme|plan))\b',
    ]
    
    # Patterns that make promises (should be softened)
    PROMISSORY_PATTERNS = [
        (r'\bwill definitely\b', 'should'),
        (r'\bguaranteed to\b', 'expected to'),
        (r'\b100% sure\b', 'likely'),
        (r'\bwe promise\b', 'we aim to'),
        (r'\balways works\b', 'typically works'),
        (r'\bnever fails\b', 'rarely fails'),
    ]
    
    # Phrases to avoid (potentially accusatory or blaming)
    BLAME_PATTERNS = [
        (r'\byou failed to\b', 'there was an issue with'),
        (r'\byour mistake\b', 'the issue'),
        (r'\byou forgot to\b', 'it appears that'),
        (r'\byou did not\b', 'we noticed that'),
        (r'\byour fault\b', 'this issue'),
        (r'\bwrong on your end\b', 'an issue occurred'),
    ]
    
    # Safe disclaimer to append when needed
    DISCLAIMER = (
        "For account-specific queries, please contact our support team."
    )
    
    def __init__(self, strict_mode: bool = False):
        """
        Initialize guardrails.
        
        Args:
            strict_mode: If True, block any response with financial terms
        """
        self.strict_mode = strict_mode
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Pre-compile regex patterns for efficiency."""
        self.financial_patterns_compiled = [
            re.compile(p, re.IGNORECASE) 
            for p in self.FINANCIAL_ADVICE_PATTERNS
        ]
    
    def check_and_sanitize(self, text: str) -> Tuple[str, List[str]]:
        """
        Check text for compliance issues and sanitize.
        
        Args:
            text: The response text to check
            
        Returns:
            Tuple of (sanitized_text, list_of_warnings)
        """
        warnings = []
        sanitized = text
        
        # Check for financial advice
        for pattern in self.financial_patterns_compiled:
            if pattern.search(sanitized):
                if self.strict_mode:
                    warnings.append("BLOCKED: Contains financial advice patterns")
                    return self._get_financial_fallback(), warnings
                else:
                    warnings.append("WARNING: Contains financial terminology")
        
        # Soften promissory language
        for pattern, replacement in self.PROMISSORY_PATTERNS:
            if re.search(pattern, sanitized, re.IGNORECASE):
                sanitized = re.sub(pattern, replacement, sanitized, flags=re.IGNORECASE)
                warnings.append(f"Softened promissory language: {pattern}")
        
        # Remove blame language
        for pattern, replacement in self.BLAME_PATTERNS:
            if re.search(pattern, sanitized, re.IGNORECASE):
                sanitized = re.sub(pattern, replacement, sanitized, flags=re.IGNORECASE)
                warnings.append(f"Removed blame language: {pattern}")
        
        return sanitized, warnings
    
    def _get_financial_fallback(self) -> str:
        """Return safe fallback for blocked financial content."""
        return (
            "I can help you with verification and onboarding issues. "
            "For financial queries like investments or loans, "
            "please speak with our customer support team."
        )
    
    def add_disclaimer_if_needed(self, text: str, topics: List[str]) -> str:
        """
        Add disclaimer if discussing sensitive topics.
        
        Args:
            text: The response text
            topics: List of detected topics
            
        Returns:
            Text with disclaimer appended if needed
        """
        sensitive_topics = ['payment', 'transaction', 'money', 'bank']
        
        if any(topic in sensitive_topics for topic in topics):
            if self.DISCLAIMER not in text:
                return f"{text}\n\n{self.DISCLAIMER}"
        
        return text
    
    def validate_json_response(self, response: dict) -> Tuple[dict, List[str]]:
        """
        Validate and sanitize a full JSON response.
        
        Args:
            response: The response dictionary
            
        Returns:
            Tuple of (sanitized_response, warnings)
        """
        all_warnings = []
        sanitized = response.copy()
        
        # Sanitize text fields
        text_fields = ['explanation', 'user_message', 'predicted_drop_reason']
        for field in text_fields:
            if field in sanitized and isinstance(sanitized[field], str):
                sanitized[field], warnings = self.check_and_sanitize(sanitized[field])
                all_warnings.extend(warnings)
        
        # Sanitize nudges
        if 'nudges' in sanitized and isinstance(sanitized['nudges'], dict):
            for key in ['explanatory', 'cta', 'empathetic']:
                if key in sanitized['nudges']:
                    sanitized['nudges'][key], warnings = self.check_and_sanitize(
                        sanitized['nudges'][key]
                    )
                    all_warnings.extend(warnings)
        
        return sanitized, all_warnings


class IntentClassifier:
    """
    Classifies user intent for routing purposes.
    
    Supported intents:
    - dropoff_help: User needs help with verification drop-off
    - status_check: User wants to check their status
    - how_to: User asking how to do something
    - complaint: User expressing frustration/complaint
    - general_faq: General questions
    - out_of_scope: Not related to verification
    """
    
    INTENT_PATTERNS = {
        'dropoff_help': [
            r'\b(why|what happened|failed|rejected|issue|problem|error)\b',
            r'\b(kyc|vkyc|ekyc|verification|otp)\b.*\b(fail|issue|reject)\b',
            r'\b(not (working|going|completing))\b',
            r'\b(stuck|blocked|cannot proceed)\b',
        ],
        'status_check': [
            r'\b(status|where|progress|pending)\b',
            r'\b(check|track)\b.*\b(application|verification)\b',
            r'\b(how long|when will)\b',
        ],
        'how_to': [
            r'\bhow (do|can|to)\b',
            r'\bwhat (do i need|should i|documents)\b',
            r'\b(steps|process|guide)\b',
        ],
        'complaint': [
            r'\b(frustrated|angry|upset|annoyed)\b',
            r'\b(terrible|worst|bad) (service|experience)\b',
            r'\b(complaint|complain)\b',
            r'\b(unacceptable|ridiculous)\b',
        ],
        'general_faq': [
            r'\b(what is|explain|tell me about)\b',
            r'\b(faq|frequently asked)\b',
            r'\b(information|details) about\b',
        ],
    }
    
    def __init__(self, llm_client=None):
        """
        Initialize intent classifier.
        
        Args:
            llm_client: Optional LLM client for advanced classification
        """
        self.llm_client = llm_client
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns."""
        self.compiled_patterns = {}
        for intent, patterns in self.INTENT_PATTERNS.items():
            self.compiled_patterns[intent] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]
    
    def classify(self, query: str, user_state: dict = None) -> Tuple[str, float]:
        """
        Classify the intent of a query.
        
        Args:
            query: The user's query
            user_state: Optional user state for context
            
        Returns:
            Tuple of (intent_name, confidence_score)
        """
        if not query:
            # No query - assume dropoff help based on user state
            return ('dropoff_help', 0.8)
        
        query_lower = query.lower()
        
        # Score each intent
        intent_scores = {}
        for intent, patterns in self.compiled_patterns.items():
            score = 0
            for pattern in patterns:
                if pattern.search(query_lower):
                    score += 1
            if score > 0:
                intent_scores[intent] = score / len(patterns)
        
        # Get highest scoring intent
        if intent_scores:
            best_intent = max(intent_scores, key=intent_scores.get)
            confidence = min(intent_scores[best_intent] + 0.3, 1.0)
            return (best_intent, confidence)
        
        # Default to dropoff_help if user_state exists
        if user_state and user_state.get('stage_dropped'):
            return ('dropoff_help', 0.6)
        
        return ('general_faq', 0.4)
    
    def classify_with_llm(self, query: str, user_state: dict = None) -> Tuple[str, float]:
        """
        Use LLM for more accurate intent classification.
        
        Falls back to rule-based if LLM unavailable.
        """
        if not self.llm_client:
            return self.classify(query, user_state)
        
        prompt = f"""
Classify the following user query into one of these intents:
- dropoff_help: User needs help with verification drop-off or failure
- status_check: User wants to check their application status
- how_to: User asking how to do something
- complaint: User expressing frustration
- general_faq: General information request
- out_of_scope: Not related to verification/onboarding

Query: "{query}"
User stage: {user_state.get('stage_dropped', 'unknown') if user_state else 'unknown'}

Respond with just the intent name:
"""
        
        try:
            response = self.llm_client.generate(prompt).strip().lower()
            
            # Map response to known intent
            known_intents = ['dropoff_help', 'status_check', 'how_to', 
                           'complaint', 'general_faq', 'out_of_scope']
            
            for intent in known_intents:
                if intent in response:
                    return (intent, 0.85)
            
            # Fallback to rule-based
            return self.classify(query, user_state)
            
        except Exception:
            return self.classify(query, user_state)
