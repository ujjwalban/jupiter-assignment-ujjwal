"""
Nudge Generation Engine.

This module generates user-facing nudge messages in three styles:
- Explanatory: Explains what went wrong and how to fix it
- CTA: Short call-to-action message
- Empathetic: Emotionally sensitive, reassuring message

Supports multi-lingual output (English + Hindi).
"""

from typing import Optional, List, Dict

from core.models import UserState, ReasonResult, NudgeResult, NudgeSet
from services.llm_client import LLMClient


# Hindi translations for common phrases
HINDI_TEMPLATES = {
    "vkyc": {
        "explanatory": (
            "ऐसा लगता है कि आपका वीडियो KYC पूरा नहीं हो पाया क्योंकि यह "
            "उपलब्ध समय के बाहर किया गया था। कृपया सुबह 9 बजे से रात 11 बजे के बीच "
            "पुनः प्रयास करें, विशेषकर दोपहर 12 बजे से शाम 6 बजे के बीच।"
        ),
        "cta": "अपना वीडियो KYC सुबह 9 बजे से रात 11 बजे के बीच पुनः करें।",
        "empathetic": (
            "ये तकनीकी समस्याएं कभी-कभी होती हैं और यह आपकी गलती नहीं है। "
            "बस सही समय पर दोबारा प्रयास करें और हम आपकी सहायता करेंगे।"
        ),
    },
    "ekyc": {
        "explanatory": (
            "आपके दस्तावेज़ों का सत्यापन पूरा नहीं हो सका। कृपया सुनिश्चित करें कि "
            "दस्तावेज़ स्पष्ट और पढ़ने योग्य हैं, और सभी विवरण सही हैं।"
        ),
        "cta": "स्पष्ट छवियों के साथ अपने दस्तावेज़ दोबारा अपलोड करें।",
        "empathetic": (
            "दस्तावेज़ सत्यापन में कभी-कभी समस्याएं आती हैं। चिंता न करें, "
            "स्पष्ट छवियों के साथ पुनः प्रयास करने से आमतौर पर काम हो जाता है।"
        ),
    },
    "otp": {
        "explanatory": (
            "OTP सत्यापन में समस्या हुई। यह समय समाप्त होने या नेटवर्क विलंब "
            "के कारण हो सकता है। कृपया नया OTP मांगें और तुरंत दर्ज करें।"
        ),
        "cta": "नया OTP मांगें और 60 सेकंड के भीतर दर्ज करें।",
        "empathetic": (
            "OTP समस्याएं नेटवर्क विलंब के कारण कई उपयोगकर्ताओं को होती हैं। "
            "बस एक नया कोड मांगें और हम आपको आगे बढ़ाएंगे।"
        ),
    },
    "payment": {
        "explanatory": (
            "आपका भुगतान प्रोसेस नहीं हो सका। कृपया अपने खाते की शेष राशि जांचें "
            "और पुनः प्रयास करें। यदि समस्या बनी रहती है, तो अपने बैंक से संपर्क करें।"
        ),
        "cta": "अपने खाते की शेष राशि जांचें और भुगतान पुनः करें।",
        "empathetic": (
            "भुगतान समस्याएं निराशाजनक होती हैं लेकिन आमतौर पर आसानी से ठीक हो जाती हैं। "
            "एक पल रुकें, अपने विवरण जांचें, और हमें विश्वास है कि यह काम करेगा।"
        ),
    },
    "generic": {
        "explanatory": (
            "सत्यापन प्रक्रिया में एक समस्या आई। कृपया सभी विवरण सही होने की पुष्टि करें "
            "और पुनः प्रयास करें।"
        ),
        "cta": "अपना सत्यापन पूरा करने के लिए पुनः प्रयास करें।",
        "empathetic": (
            "हम समझते हैं कि यह निराशाजनक है। तकनीकी समस्याएं कभी-कभी होती हैं "
            "और हम आपकी मदद के लिए यहाँ हैं।"
        ),
    },
}


class NudgeGenerator:
    """
    Generates user-facing nudge messages based on drop-off analysis.
    
    Uses LLM to create personalized, contextual messages that are:
    - Clear and simple
    - Non-blaming
    - Helpful and actionable
    - Multi-lingual (English + Hindi)
    """
    
    SUPPORTED_LANGUAGES = ["en", "hi"]
    
    def __init__(self, llm_client: LLMClient):
        """
        Initialize the nudge generator.
        
        Args:
            llm_client: LLM client for generating nudges
        """
        self.llm_client = llm_client
    
    def generate_nudges(
        self,
        user_state: UserState,
        reason: ReasonResult,
        language: Optional[str] = None
    ) -> NudgeResult:
        """
        Generate all three nudge styles for a user.
        
        Args:
            user_state: The user's state context
            reason: The reasoning result with predicted cause
            language: Language code (default: from user_state or 'en')
            
        Returns:
            NudgeResult containing all three nudge styles
        """
        # Determine language
        lang = language or user_state.language or "en"
        
        # Generate each nudge type
        explanatory = self._generate_explanatory_nudge(
            user_state, reason, lang
        )
        cta = self._generate_cta_nudge(
            user_state, reason, lang
        )
        empathetic = self._generate_empathetic_nudge(
            user_state, reason, lang
        )
        
        return NudgeResult(
            nudges=NudgeSet(
                explanatory=explanatory,
                cta=cta,
                empathetic=empathetic
            ),
            citations=reason.citations[:2]  # Pass through top citations
        )
    
    def generate_multilingual_nudges(
        self,
        user_state: UserState,
        reason: ReasonResult
    ) -> Dict[str, NudgeSet]:
        """
        Generate nudges in all supported languages.
        
        Args:
            user_state: The user's state context
            reason: The reasoning result
            
        Returns:
            Dictionary mapping language code to NudgeSet
        """
        result = {}
        for lang in self.SUPPORTED_LANGUAGES:
            nudge_result = self.generate_nudges(user_state, reason, lang)
            result[lang] = nudge_result.nudges
        return result

    def _get_hindi_template(self, stage: str, nudge_type: str) -> Optional[str]:
        """Get Hindi template for a given stage and nudge type."""
        stage_lower = stage.lower() if stage else "generic"
        
        # Map stage to template key
        if "vkyc" in stage_lower or "video" in stage_lower:
            template_key = "vkyc"
        elif "ekyc" in stage_lower or "document" in stage_lower:
            template_key = "ekyc"
        elif "otp" in stage_lower:
            template_key = "otp"
        elif "payment" in stage_lower:
            template_key = "payment"
        else:
            template_key = "generic"
        
        return HINDI_TEMPLATES.get(template_key, {}).get(nudge_type)
    
    def _generate_explanatory_nudge(
        self,
        user_state: UserState,
        reason: ReasonResult,
        language: str
    ) -> str:
        """
        Generate an explanatory nudge (2-4 lines).
        
        Explains what went wrong and how to fix it.
        """
        # For Hindi, prefer templates for faster/consistent response
        if language == "hi":
            template = self._get_hindi_template(user_state.stage_dropped, "explanatory")
            if template:
                return template
        
        steps_text = ""
        if reason.steps_to_fix:
            steps_text = f"\nSteps to fix: {', '.join(reason.steps_to_fix[:2])}"
        
        lang_instruction = ""
        if language == "hi":
            lang_instruction = "\nIMPORTANT: Generate the message in Hindi (हिंदी में)."
        
        prompt = f"""
Generate an explanatory nudge message for a user.

Stage: {user_state.stage_dropped}
Issue: {reason.predicted_drop_reason}
Explanation: {reason.explanation}{steps_text}
Language: {language}{lang_instruction}

Create a 2-4 line message that:
- Explains what went wrong in simple terms
- Provides clear steps to fix the issue
- Uses friendly, helpful tone
- Does NOT blame the user

Generate only the nudge message, nothing else. Do not use quotes.
"""
        
        return self.llm_client.generate(prompt.strip(), max_tokens=512)
    
    def _generate_cta_nudge(
        self,
        user_state: UserState,
        reason: ReasonResult,
        language: str
    ) -> str:
        """
        Generate a CTA (call-to-action) nudge.
        
        Short, action-focused message.
        """
        # For Hindi, prefer templates
        if language == "hi":
            template = self._get_hindi_template(user_state.stage_dropped, "cta")
            if template:
                return template
        
        primary_step = ""
        if reason.steps_to_fix:
            primary_step = reason.steps_to_fix[0]
        
        lang_instruction = ""
        if language == "hi":
            lang_instruction = "\nIMPORTANT: Generate the message in Hindi (हिंदी में)."
        
        prompt = f"""
Generate a short CTA nudge message for a user.

Stage: {user_state.stage_dropped}
Issue: {reason.predicted_drop_reason}
Primary action: {primary_step}
Language: {language}{lang_instruction}

Create a single line (max 15 words) that:
- Focuses on the MAIN action the user should take
- Is clear and direct
- Creates urgency without pressure

Generate only the CTA message, nothing else. Keep it very short. Do not use quotes.
"""
        
        return self.llm_client.generate(prompt.strip(), max_tokens=2048)
    def _generate_empathetic_nudge(
        self,
        user_state: UserState,
        reason: ReasonResult,
        language: str
    ) -> str:
        """
        Generate an empathetic nudge.
        
        Emotionally sensitive, non-blaming, reassuring message.
        """
        # For Hindi, prefer templates
        if language == "hi":
            template = self._get_hindi_template(user_state.stage_dropped, "empathetic")
            if template:
                return template
        
        lang_instruction = ""
        if language == "hi":
            lang_instruction = "\nIMPORTANT: Generate the message in Hindi (हिंदी में)."
        
        prompt = f"""
Generate an empathetic nudge message for a user who encountered an issue.

Stage: {user_state.stage_dropped}
Issue: {reason.predicted_drop_reason}
Language: {language}{lang_instruction}

Create a 2-3 line message that:
- Acknowledges the frustration
- Reassures the user it's not their fault
- Mentions that this is a common issue
- Encourages them to try again
- Uses warm, supportive tone

Generate only the empathetic message, nothing else. Do not use quotes.
"""
        
        return self.llm_client.generate(prompt.strip(), max_tokens=512)
    
    def generate_single_nudge(
        self,
        nudge_type: str,
        user_state: UserState,
        reason: ReasonResult,
        language: Optional[str] = None
    ) -> str:
        """
        Generate a single nudge of specified type.
        
        Args:
            nudge_type: One of 'explanatory', 'cta', 'empathetic'
            user_state: The user's state
            reason: The reasoning result
            language: Optional language code
            
        Returns:
            The generated nudge string
        """
        lang = language or user_state.language or "en"
        
        if nudge_type == "explanatory":
            return self._generate_explanatory_nudge(user_state, reason, lang)
        elif nudge_type == "cta":
            return self._generate_cta_nudge(user_state, reason, lang)
        elif nudge_type == "empathetic":
            return self._generate_empathetic_nudge(user_state, reason, lang)
        else:
            raise ValueError(f"Unknown nudge type: {nudge_type}")
    
    def generate_compliance_safe_nudge(
        self,
        user_state: UserState,
        reason: ReasonResult,
        language: str = "en"
    ) -> str:
        """
        Generate a compliance-safe version of the nudge.
        
        Avoids any financial advice or promissory language.
        
        Args:
            user_state: User state
            reason: Reasoning result
            language: Language code
            
        Returns:
            Compliance-safe nudge message
        """
        prompt = f"""
Generate a compliance-safe nudge message for a fintech application.

Stage: {user_state.stage_dropped}
Issue: {reason.predicted_drop_reason}

Requirements:
- NO financial advice
- NO promises or guarantees
- NO specific monetary amounts
- Recommend contacting support for account-specific issues
- Use soft, non-committal language

Generate only the nudge message. Do not use quotes.
"""
        
        return self.llm_client.generate(prompt.strip(), max_tokens=512)

