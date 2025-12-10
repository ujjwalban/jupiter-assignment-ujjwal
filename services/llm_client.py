"""
LLM Client abstraction layer.

This module provides an abstract interface for LLM providers, allowing easy
swapping between OpenAI, Claude, Llama, or any other LLM backend.

To add a new LLM provider:
1. Create a new class that inherits from LLMClient
2. Implement the generate() method
3. Update the dependency injection in main.py

Example for OpenAI:
    from openai import OpenAI
    
    class OpenAIClient(LLMClient):
        def __init__(self, api_key: str, model: str = "gpt-4"):
            self.client = OpenAI(api_key=api_key)
            self.model = model
        
        def generate(self, prompt: str, **kwargs) -> str:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs
            )
            return response.choices[0].message.content

Example for Anthropic Claude:
    from anthropic import Anthropic
    
    class ClaudeClient(LLMClient):
        def __init__(self, api_key: str, model: str = "claude-3-sonnet-20240229"):
            self.client = Anthropic(api_key=api_key)
            self.model = model
        
        def generate(self, prompt: str, **kwargs) -> str:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
                **kwargs
            )
            return response.content[0].text
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import re


class LLMClient(ABC):
    """
    Abstract base class for LLM clients.
    
    All LLM providers must implement this interface to be compatible
    with the orchestration layer.
    """
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate a response from the LLM given a prompt.
        
        Args:
            prompt: The input prompt/instruction for the LLM
            **kwargs: Additional provider-specific parameters
                     (e.g., temperature, max_tokens)
        
        Returns:
            The generated text response from the LLM
        """
        pass
    
    def generate_json(self, prompt: str, **kwargs) -> str:
        """
        Generate a JSON response from the LLM.
        
        Useful for structured outputs. Adds JSON formatting instructions
        to the prompt.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional parameters
            
        Returns:
            A string that should be valid JSON
        """
        json_prompt = f"{prompt}\n\nRespond ONLY with valid JSON, no other text."
        return self.generate(json_prompt, **kwargs)


class DummyLLMClient(LLMClient):
    """
    A dummy LLM client that returns templated responses.
    
    This is useful for:
    - Development and testing without API costs
    - Demonstrating the system architecture
    - Fallback when real LLM is unavailable
    
    The responses are based on keyword matching in the prompt.
    """
    
    def __init__(self, default_response: Optional[str] = None):
        """
        Initialize the dummy client.
        
        Args:
            default_response: Optional default response when no template matches
        """
        self.default_response = default_response or "I understand you need help with your account."
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate a templated response based on prompt keywords.
        
        Args:
            prompt: The input prompt to analyze
            **kwargs: Ignored in dummy implementation
            
        Returns:
            A templated response string
        """
        prompt_lower = prompt.lower()
        
        # Check for nudge generation requests
        if "explanatory" in prompt_lower and "nudge" in prompt_lower:
            return self._generate_explanatory_nudge(prompt)
        elif "cta" in prompt_lower and "nudge" in prompt_lower:
            return self._generate_cta_nudge(prompt)
        elif "empathetic" in prompt_lower and "nudge" in prompt_lower:
            return self._generate_empathetic_nudge(prompt)
        
        # Check for steps to fix
        if "steps" in prompt_lower or "fix" in prompt_lower:
            return self._generate_steps(prompt)

        # Check for reasoning/explanation requests
        if "explain" in prompt_lower or "reason" in prompt_lower:
            return self._generate_explanation(prompt)
        
        # Check for user message generation
        if "user message" in prompt_lower or "final message" in prompt_lower:
            return self._generate_user_message(prompt)
        
        return self.default_response
    
    def _generate_explanatory_nudge(self, prompt: str) -> str:
        """Generate an explanatory nudge based on context in prompt."""
        if "vkyc" in prompt.lower():
            return (
                "It looks like your video KYC didn't go through because it was "
                "tried outside the supported hours. Please retry between 9am and 11pm, "
                "ideally between 12pm-6pm for a smoother experience."
            )
        elif "ekyc" in prompt.lower():
            return (
                "Your eKYC verification couldn't be completed. This could be due to "
                "document readability issues or a mismatch in details. Please ensure "
                "your documents are clear and details match exactly."
            )
        elif "otp" in prompt.lower():
            return (
                "We noticed an issue with OTP verification. This might be due to "
                "network delays or entering an expired OTP. Please request a fresh "
                "OTP and enter it promptly."
            )
        elif "payment" in prompt.lower():
            return (
                "Your payment couldn't be processed. This could be due to insufficient "
                "funds or a temporary bank issue. Please check your account balance "
                "and try again."
            )
        return (
            "We noticed an issue during your verification process. Please try again "
            "and ensure all details are entered correctly."
        )
    
    def _generate_cta_nudge(self, prompt: str) -> str:
        """Generate a CTA nudge based on context in prompt."""
        if "vkyc" in prompt.lower():
            return "Retry your video KYC between 9am and 11pm (12-6pm works best)."
        elif "ekyc" in prompt.lower():
            return "Re-upload your documents ensuring they're clear and readable."
        elif "otp" in prompt.lower():
            return "Request a new OTP and enter it within 60 seconds."
        elif "payment" in prompt.lower():
            return "Check your account balance and retry the payment."
        return "Complete your verification to continue with onboarding."
    
    def _generate_empathetic_nudge(self, prompt: str) -> str:
        """Generate an empathetic nudge based on context in prompt."""
        if "vkyc" in prompt.lower():
            return (
                "These video KYC issues are common and not your fault. Just try again "
                "within the supported hours and we should be able to complete it."
            )
        elif "ekyc" in prompt.lower():
            return (
                "Document verification can sometimes be tricky. Don't worry - many "
                "users face this. A quick retry with clearer images usually does the trick."
            )
        elif "otp" in prompt.lower():
            return (
                "OTP issues happen to many users due to network delays. It's not your "
                "fault. Just request a fresh code and we'll get you through."
            )
        elif "payment" in prompt.lower():
            return (
                "Payment hiccups are frustrating but usually easy to fix. Take a moment, "
                "verify your details, and we're confident it'll work on retry."
            )
        return (
            "We understand this is frustrating. Many users face similar issues and "
            "we're here to help you complete the process smoothly."
        )
    
    def _generate_explanation(self, prompt: str) -> str:
        """Generate an explanation based on context in prompt."""
        if "vkyc" in prompt.lower() and ("timing" in prompt.lower() or "hour" in prompt.lower()):
            return (
                "Based on the error codes and timestamp, VKYC was likely attempted "
                "outside the supported time window (9am-11pm). The system returns "
                "VKYC_NOT_AVAILABLE when the video KYC service is offline."
            )
        elif "vkyc" in prompt.lower():
            return (
                "The VKYC process encountered an issue. This could be related to "
                "timing, connectivity, or agent availability."
            )
        elif "ekyc" in prompt.lower():
            return (
                "The eKYC verification failed, likely due to document quality issues "
                "or a mismatch between entered details and document information."
            )
        elif "otp" in prompt.lower():
            return (
                "OTP verification failed, possibly due to expired OTP, network delays, "
                "or incorrect entry."
            )
        return "An issue was detected during the verification process."
    
    def _generate_steps(self, prompt: str) -> str:
        """Generate steps to fix based on context."""
        if "vkyc" in prompt.lower():
            return (
                "1. Retry VKYC between 9am and 11pm\n"
                "2. Prefer 12pm-6pm for best availability\n"
                "3. Ensure good lighting and a stable internet connection\n"
                "4. Keep your PAN card and pen/paper ready"
            )
        elif "ekyc" in prompt.lower():
            return (
                "1. Ensure documents are well-lit and clearly readable\n"
                "2. Check that all details match exactly\n"
                "3. Use original documents, not photocopies\n"
                "4. Retry the verification process"
            )
        elif "otp" in prompt.lower():
            return (
                "1. Request a fresh OTP\n"
                "2. Enter the OTP within 60 seconds\n"
                "3. Ensure you have stable network connectivity\n"
                "4. Check for the OTP in SMS, not just notifications"
            )
        return (
            "1. Check your internet connection\n"
            "2. Retry the process\n"
            "3. Contact support if the issue persists"
        )
    
    def _generate_user_message(self, prompt: str) -> str:
        """Generate a final user-facing message."""
        if "vkyc" in prompt.lower():
            return (
                "It looks like your video KYC didn't go through because it was probably "
                "attempted outside the supported hours. Please retry between 9am and 11pm, "
                "ideally 12-6pm, and keep your PAN card and a pen and paper ready."
            )
        elif "ekyc" in prompt.lower():
            return (
                "Your document verification needs a quick retry. Please ensure your "
                "documents are clearly visible and all details match what you've entered."
            )
        elif "otp" in prompt.lower():
            return (
                "We noticed an OTP issue. Please request a fresh OTP and enter it "
                "quickly. Make sure you have good network connectivity."
            )
        elif "payment" in prompt.lower():
            return (
                "Your payment couldn't be completed. Please verify your account has "
                "sufficient funds and try again. If the issue persists, contact your bank."
            )
        return (
            "We noticed an issue during your verification. Please try again and ensure "
            "all details are entered correctly. We're here to help!"
        )


class GeminiLLMClient(LLMClient):
    """
    LLM client using Google's Gemini API.
    
    Requires the google-generativeai package:
        pip install google-generativeai
    
    Set GEMINI_API_KEY environment variable or pass it to constructor.
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None, 
        model: str = "gemini-2.5-flash"
    ):
        """
        Initialize Gemini client.
        
        Args:
            api_key: Gemini API key (or set GEMINI_API_KEY env var)
            model: Model to use (default: gemini-1.5-flash)
        """
        import os
        
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "Gemini API key required. Set GEMINI_API_KEY environment variable "
                "or pass api_key to constructor."
            )
        
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(model)
            self._genai = genai
        except ImportError:
            raise ImportError(
                "google-generativeai package required. "
                "Install with: pip install google-generativeai"
            )
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate a response using Gemini API.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
            
        Returns:
            Generated text response
        """
        try:
            # Set up generation config
            generation_config = self._genai.GenerationConfig(
                temperature=kwargs.get("temperature", 0.7),
                max_output_tokens=kwargs.get("max_tokens", 2048),
            )
            
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config,
                request_options={"timeout": 100}
            )
            
            return response.text
            
        except Exception as e:
            # Return a fallback response on error
            return f"I apologize, but I encountered an issue processing your request. Please try again. {e}"


def get_llm_client() -> LLMClient:
    """
    Factory function to get the appropriate LLM client.
    
    Currently forced to use DummyLLMClient as per user request.
    
    Returns:
        LLMClient instance (DummyLLMClient)
    """
    return DummyLLMClient()

