"""
Utility functions for the Funnel Drop Chatbot.

Contains helper functions for time processing, text manipulation,
and other common operations.
"""

from typing import Optional
from datetime import datetime
import re


def get_time_of_day_bucket(timestamp: Optional[str]) -> str:
    """
    Convert an ISO timestamp to a time-of-day bucket.
    
    This is useful for identifying issues related to service availability
    (e.g., VKYC not available during certain hours).
    
    Args:
        timestamp: ISO format timestamp string, e.g., "2025-03-14T10:22:00Z"
        
    Returns:
        One of: "early_morning", "morning", "afternoon", "evening", "late_night", "unknown"
    """
    if not timestamp:
        return "unknown"
    
    try:
        # Parse ISO timestamp
        # Handle various formats
        timestamp = timestamp.replace('Z', '+00:00')
        dt = datetime.fromisoformat(timestamp)
        hour = dt.hour
        
        if 0 <= hour < 6:
            return "late_night"
        elif 6 <= hour < 9:
            return "early_morning"
        elif 9 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 21:
            return "evening"
        else:  # 21-23
            return "late_night"
    except (ValueError, TypeError):
        return "unknown"


def is_within_vkyc_hours(timestamp: Optional[str]) -> bool:
    """
    Check if a timestamp falls within VKYC available hours (9am-11pm).
    
    Args:
        timestamp: ISO format timestamp string
        
    Returns:
        True if within VKYC hours, False otherwise
    """
    if not timestamp:
        return True  # Assume available if no timestamp
    
    try:
        timestamp = timestamp.replace('Z', '+00:00')
        dt = datetime.fromisoformat(timestamp)
        hour = dt.hour
        
        # VKYC typically available 9am to 11pm (9:00 to 22:59)
        return 9 <= hour < 23
    except (ValueError, TypeError):
        return True


def normalize_stage_name(stage: str) -> str:
    """
    Normalize stage names to a consistent format.
    
    Args:
        stage: The stage name (e.g., "VKYC", "v-kyc", "video-kyc")
        
    Returns:
        Normalized lowercase stage name (e.g., "vkyc")
    """
    if not stage:
        return "unknown"
    
    stage_lower = stage.lower().strip()
    
    # Common variations mapping
    stage_mappings = {
        'vkyc': 'vkyc',
        'v-kyc': 'vkyc',
        'video-kyc': 'vkyc',
        'videokyc': 'vkyc',
        'video_kyc': 'vkyc',
        'video kyc': 'vkyc',
        'ekyc': 'ekyc',
        'e-kyc': 'ekyc',
        'document-kyc': 'ekyc',
        'doc-kyc': 'ekyc',
        'otp': 'otp',
        'otp_activation': 'otp',
        'otp-activation': 'otp',
        'activation': 'otp',
        'payment': 'payment',
        'pay': 'payment',
        'transaction': 'payment',
    }
    
    return stage_mappings.get(stage_lower, stage_lower)


def extract_error_type(error_code: str) -> str:
    """
    Extract the error type/category from an error code.
    
    Args:
        error_code: The error code (e.g., "VKYC_NOT_AVAILABLE")
        
    Returns:
        The error type/category (e.g., "availability")
    """
    if not error_code:
        return "unknown"
    
    error_lower = error_code.lower()
    
    if any(x in error_lower for x in ['not_available', 'unavailable', 'offline']):
        return "availability"
    elif any(x in error_lower for x in ['timeout', 'timed_out', 'expired']):
        return "timeout"
    elif any(x in error_lower for x in ['invalid', 'mismatch', 'wrong']):
        return "validation"
    elif any(x in error_lower for x in ['network', 'connection', 'connectivity']):
        return "network"
    elif any(x in error_lower for x in ['reject', 'denied', 'failed']):
        return "rejection"
    elif any(x in error_lower for x in ['retry', 'limit', 'exceeded']):
        return "limit"
    else:
        return "other"


def clean_text_for_search(text: str) -> str:
    """
    Clean and normalize text for search operations.
    
    Args:
        text: The input text
        
    Returns:
        Cleaned text suitable for keyword matching
    """
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters except spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def calculate_confidence_boost(
    has_rag_results: bool,
    error_codes_matched: bool,
    stage_matched: bool,
    timing_relevant: bool
) -> float:
    """
    Calculate a confidence boost based on various matching signals.
    
    Args:
        has_rag_results: Whether RAG returned relevant results
        error_codes_matched: Whether error codes matched patterns
        stage_matched: Whether stage type matched
        timing_relevant: Whether timing was a factor
        
    Returns:
        A confidence multiplier between 0.5 and 1.0
    """
    base_confidence = 0.3
    boosts = 0.0
    
    if has_rag_results:
        boosts += 0.2
    if error_codes_matched:
        boosts += 0.15
    if stage_matched:
        boosts += 0.1
    if timing_relevant:
        boosts += 0.05
    
    return min(base_confidence + boosts, 1.0)


def format_steps_as_list(steps: str) -> list:
    """
    Convert a string of steps to a list.
    
    Handles various formats like numbered lists, bullet points, or newlines.
    
    Args:
        steps: String containing steps
        
    Returns:
        List of individual step strings
    """
    if not steps:
        return []
    
    # Split by newlines first
    lines = steps.strip().split('\n')
    
    result = []
    for line in lines:
        # Remove numbering, bullets, etc.
        cleaned = re.sub(r'^[\d\.\)\-\*]+\s*', '', line.strip())
        if cleaned:
            result.append(cleaned)
    
    return result


def safe_get(dictionary: dict, *keys, default=None):
    """
    Safely get nested dictionary values.
    
    Args:
        dictionary: The dictionary to search
        *keys: Chain of keys to traverse
        default: Default value if not found
        
    Returns:
        The value if found, default otherwise
    """
    current = dictionary
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current
