"""
RAG (Retrieval-Augmented Generation) Pipeline.

This module handles:
- Loading and chunking the funnel context document
- Building semantic and keyword indexes
- Hybrid retrieval with semantic + keyword search
- Reranking with metadata boosts
"""

import os
import re
import math
from typing import List, Tuple, Optional, Dict, Any

from core.models import Document, UserState
from services.embeddings import DummyEmbeddingClient
from services.vector_store.vector_store import InMemoryVectorStore
from core.utils import clean_text_for_search, normalize_stage_name


# =============================================================================
# DOCUMENT LOADING
# =============================================================================

def load_context_file(path: str = "./data/context.txt") -> str:
    """
    Load the funnel context document from disk.
    
    Args:
        path: Path to the context file
        
    Returns:
        The file contents as a string, or empty string if file not found
    """
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"Warning: Context file not found at {path}. Using fallback content.")
        return _get_fallback_context()
    except Exception as e:
        print(f"Error loading context file: {e}. Using fallback content.")
        return _get_fallback_context()


def _get_fallback_context() -> str:
    """
    Return fallback context when the main file is not available.
    
    This provides basic funnel information for demonstration purposes.
    """
    return """
# Funnel Drop Recovery Guide

## VKYC (Video KYC) Stage

### VKYC Timing
VKYC service is available only during specific hours:
- Available: 9:00 AM to 11:00 PM IST
- Best availability: 12:00 PM to 6:00 PM IST
- Not available during: 11:00 PM to 9:00 AM IST

### VKYC Common Errors
- VKYC_NOT_AVAILABLE: Service is offline or outside operating hours
- VKYC_QUEUE_FULL: Too many users in queue, try again later
- VKYC_CONNECTION_FAILED: Network issue during video call
- VKYC_AGENT_UNAVAILABLE: No agents available at this time

### VKYC Troubleshooting
1. Check if you're attempting within available hours (9am-11pm)
2. Ensure stable internet connection (preferably WiFi)
3. Good lighting is required for face verification
4. Keep your PAN card and a pen/paper ready
5. Prefer attempting between 12pm-6pm for best success rate

---

## eKYC (Document KYC) Stage

### eKYC Common Errors
- EKYC_DOCUMENT_UNREADABLE: Document image is blurry or poorly lit
- EKYC_MISMATCH: Details don't match between sources
- EKYC_INVALID_DOCUMENT: Document type not supported
- EKYC_EXPIRED: Document has expired

### eKYC Troubleshooting
1. Ensure document is clearly visible and well-lit
2. Avoid glare and shadows on the document
3. All corners of the document should be visible
4. Details on document must match entered information exactly
5. Use original documents, not photocopies

---

## OTP Activation Stage

### OTP Common Errors
- OTP_EXPIRED: OTP was not entered within validity period (usually 60s)
- OTP_INVALID: Incorrect OTP entered
- OTP_LIMIT_EXCEEDED: Too many OTP requests, cooldown required
- OTP_DELIVERY_FAILED: SMS delivery issues

### OTP Troubleshooting
1. Request a fresh OTP if the previous one expired
2. Enter OTP within 60 seconds of receiving
3. Check both SMS inbox and notification panel
4. Ensure mobile number is correct
5. Wait 2 minutes before requesting another OTP if limit exceeded

---

## Payment Stage

### Payment Common Errors
- PAYMENT_INSUFFICIENT_FUNDS: Account balance too low
- PAYMENT_BANK_DECLINED: Bank has declined the transaction
- PAYMENT_TIMEOUT: Transaction timed out
- PAYMENT_DAILY_LIMIT: Daily transaction limit reached

### Payment Troubleshooting
1. Verify sufficient balance in your account
2. Check with your bank if transactions are blocked
3. Try a different payment method
4. Wait and retry if timeout occurred
5. Check if daily limits have been reached

---

## FAQ

### Why was my KYC rejected?
KYC rejection can happen due to:
- Document quality issues (blurry, glare)
- Information mismatch between documents
- Incomplete or outdated documents
- Technical issues during verification

### How do I retry after a failed verification?
1. Wait for any cooldown period to expire
2. Review the error message for specific guidance
3. Ensure all prerequisites are met
4. Retry during optimal hours for VKYC

### What documents do I need?
- PAN Card (mandatory)
- Aadhaar Card / Passport / Voter ID (any one)
- Recent photograph
- Address proof (if different from ID)

### Contact Support
If issues persist after following troubleshooting steps:
- Email: support@example.com
- Phone: 1800-XXX-XXXX (9am-6pm)
- In-app chat: Available 24/7
"""


# =============================================================================
# DOCUMENT CHUNKING
# =============================================================================

def chunk_text_to_documents(text: str) -> List[Document]:
    """
    Split text into semantic chunks based on headings and structure.
    
    Chunking strategy:
    1. Split by major headings (##)
    2. Further split by subheadings (###) if section is large
    3. Assign metadata based on content analysis
    
    Args:
        text: The raw text content
        
    Returns:
        List of Document objects with IDs and metadata
    """
    if not text.strip():
        return []
    
    documents = []
    
    # Split by major sections (## headings)
    sections = re.split(r'\n(?=## )', text)
    
    for section_idx, section in enumerate(sections):
        if not section.strip():
            continue
        
        # Check if this section should be further split
        subsections = re.split(r'\n(?=### )', section)
        
        if len(subsections) > 1:
            # Has subsections - process each
            # First part might be section header without ###
            for sub_idx, subsection in enumerate(subsections):
                if not subsection.strip():
                    continue
                    
                doc = _create_document_from_chunk(
                    subsection, 
                    section_idx, 
                    sub_idx
                )
                if doc:
                    documents.append(doc)
        else:
            # No subsections - process as single chunk
            # But split if too large (> 500 words)
            words = section.split()
            if len(words) > 500:
                # Split into smaller chunks
                chunks = _split_large_section(section)
                for chunk_idx, chunk in enumerate(chunks):
                    doc = _create_document_from_chunk(
                        chunk, 
                        section_idx, 
                        chunk_idx
                    )
                    if doc:
                        documents.append(doc)
            else:
                doc = _create_document_from_chunk(section, section_idx, 0)
                if doc:
                    documents.append(doc)
    
    return documents


def _create_document_from_chunk(
    chunk: str, 
    section_idx: int, 
    sub_idx: int
) -> Optional[Document]:
    """
    Create a Document object from a text chunk with extracted metadata.
    
    Args:
        chunk: The text chunk
        section_idx: Section index for ID generation
        sub_idx: Sub-section index for ID generation
        
    Returns:
        A Document object or None if chunk is empty
    """
    chunk = chunk.strip()
    if not chunk:
        return None
    
    # Extract heading for ID generation
    heading_match = re.match(r'^#+\s*(.+?)[\n\r]', chunk)
    if heading_match:
        heading = heading_match.group(1).strip()
        id_base = _generate_chunk_id(heading)
    else:
        id_base = f"chunk_{section_idx}_{sub_idx}"
    
    # Ensure unique ID
    chunk_id = f"{id_base}"
    
    # Extract metadata
    metadata = _extract_metadata(chunk)
    
    return Document(
        id=chunk_id,
        text=chunk,
        metadata=metadata
    )


def _generate_chunk_id(heading: str) -> str:
    """
    Generate a stable chunk ID from a heading.
    
    Args:
        heading: The section heading
        
    Returns:
        A clean, lowercase ID string
    """
    # Clean and convert to ID format
    chunk_id = heading.lower()
    chunk_id = re.sub(r'[^a-z0-9\s]', '', chunk_id)
    chunk_id = re.sub(r'\s+', '_', chunk_id)
    chunk_id = f"chunk_{chunk_id}"
    
    # Truncate if too long
    if len(chunk_id) > 50:
        chunk_id = chunk_id[:50]
    
    return chunk_id


def _extract_metadata(chunk: str) -> Dict[str, Any]:
    """
    Extract metadata from chunk content using keyword analysis.
    
    Args:
        chunk: The text chunk
        
    Returns:
        Dictionary of metadata
    """
    chunk_lower = chunk.lower()
    
    metadata = {}
    
    # Detect stage type
    if 'vkyc' in chunk_lower or 'video kyc' in chunk_lower:
        metadata['stage_type'] = 'vkyc'
    elif 'ekyc' in chunk_lower or 'document kyc' in chunk_lower:
        metadata['stage_type'] = 'ekyc'
    elif 'otp' in chunk_lower or 'activation' in chunk_lower:
        metadata['stage_type'] = 'otp'
    elif 'payment' in chunk_lower or 'transaction' in chunk_lower:
        metadata['stage_type'] = 'payment'
    else:
        metadata['stage_type'] = 'generic'
    
    # Detect topic
    if 'troubleshoot' in chunk_lower or 'how to' in chunk_lower:
        metadata['topic'] = 'troubleshooting'
    elif 'faq' in chunk_lower or 'question' in chunk_lower:
        metadata['topic'] = 'faq'
    elif 'error' in chunk_lower or 'common error' in chunk_lower:
        metadata['topic'] = 'errors'
    elif 'timing' in chunk_lower or 'hour' in chunk_lower or 'available' in chunk_lower:
        metadata['topic'] = 'operational_rules'
    else:
        metadata['topic'] = 'general'
    
    # Detect dropoff stage if mentioned
    if any(x in chunk_lower for x in ['drop', 'fail', 'reject', 'issue']):
        metadata['dropoff_stage'] = metadata.get('stage_type')
    
    # Detect persona
    if 'agent' in chunk_lower or 'call script' in chunk_lower:
        metadata['persona'] = 'agent'
    elif 'ops' in chunk_lower or 'operational' in chunk_lower:
        metadata['persona'] = 'ops'
    else:
        metadata['persona'] = 'customer'
    
    return metadata


def _split_large_section(section: str, max_words: int = 400) -> List[str]:
    """
    Split a large section into smaller chunks.
    
    Tries to split at paragraph boundaries.
    
    Args:
        section: The large text section
        max_words: Maximum words per chunk
        
    Returns:
        List of smaller chunks
    """
    # Split by paragraphs
    paragraphs = re.split(r'\n\s*\n', section)
    
    chunks = []
    current_chunk = []
    current_word_count = 0
    
    for para in paragraphs:
        para_words = len(para.split())
        
        if current_word_count + para_words > max_words and current_chunk:
            # Save current chunk and start new one
            chunks.append('\n\n'.join(current_chunk))
            current_chunk = [para]
            current_word_count = para_words
        else:
            current_chunk.append(para)
            current_word_count += para_words
    
    # Don't forget the last chunk
    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))
    
    return chunks


# =============================================================================
# INDEX BUILDING
# =============================================================================

class RAGPipeline:
    """
    The main RAG pipeline that handles indexing and retrieval.
    
    Uses a combination of semantic search (via embeddings) and keyword
    search for hybrid retrieval, with metadata-based boosting.
    """
    
    def __init__(
        self,
        embedding_client: DummyEmbeddingClient,
        vector_store: InMemoryVectorStore,
        alpha: float = 0.6,
        beta: float = 0.3,
        metadata_boost: float = 0.1
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            embedding_client: Client for generating embeddings
            vector_store: Store for vector similarity search
            alpha: Weight for semantic search scores (default 0.6)
            beta: Weight for keyword search scores (default 0.3)
            metadata_boost: Weight for metadata match boosts (default 0.1)
        """
        self.embedding_client = embedding_client
        self.vector_store = vector_store
        self.alpha = alpha
        self.beta = beta
        self.metadata_boost = metadata_boost
        
        # Keyword index - simple inverted index
        self._keyword_index: Dict[str, List[str]] = {}  # word -> [doc_ids]
        self._documents: Dict[str, Document] = {}  # id -> Document
    
    def build_indexes(
        self, 
        documents: List[Document],
        show_progress: bool = True
    ) -> None:
        """
        Build both semantic (vector) and keyword indexes.
        
        Args:
            documents: List of documents to index
            show_progress: Whether to print progress messages
        """
        if not documents:
            print("Warning: No documents to index")
            return
        
        if show_progress:
            print(f"Building indexes for {len(documents)} documents...")
        
        # Store documents for reference
        self._documents = {doc.id: doc for doc in documents}
        
        # Build keyword index
        self._build_keyword_index(documents)
        
        # Generate embeddings
        embeddings = []
        for doc in documents:
            emb = self.embedding_client.embed(doc.text)
            embeddings.append(emb)
        
        # Add to vector store
        self.vector_store.add_documents(documents, embeddings)
        
        if show_progress:
            print(f"Indexed {len(documents)} documents successfully")
    
    def _build_keyword_index(self, documents: List[Document]) -> None:
        """Build an inverted index for keyword search."""
        self._keyword_index = {}
        
        for doc in documents:
            # Tokenize and clean
            words = clean_text_for_search(doc.text).split()
            
            # Add to inverted index
            for word in set(words):  # Use set to avoid duplicates per doc
                if word not in self._keyword_index:
                    self._keyword_index[word] = []
                self._keyword_index[word].append(doc.id)
    
    def retrieve_relevant_chunks(
        self,
        query: str,
        user_state: Optional[UserState] = None,
        k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve relevant document chunks using hybrid search.
        
        Combines:
        1. Semantic search via vector similarity
        2. Keyword search via inverted index
        3. Metadata boosts based on user state
        
        Args:
            query: The search query (can be user question or stage info)
            user_state: Optional user state for metadata boosting
            k: Number of results to return
            
        Returns:
            List of (Document, score) tuples, sorted by combined score
        """
        if not self._documents:
            return []
        
        # Build search query from query and user state
        search_text = self._build_search_text(query, user_state)
        
        # 1. Semantic search
        query_embedding = self.embedding_client.embed(search_text)
        semantic_results = self.vector_store.similarity_search(
            query_embedding, 
            k=k * 2  # Get more results for reranking
        )
        
        # 2. Keyword search
        keyword_scores = self._keyword_search(search_text)
        
        # 3. Combine scores with metadata boosts
        combined_results = self._combine_and_rerank(
            semantic_results,
            keyword_scores,
            user_state,
            k
        )
        
        return combined_results
    
    def _build_search_text(
        self, 
        query: Optional[str], 
        user_state: Optional[UserState]
    ) -> str:
        """Build a comprehensive search text from query and user state."""
        parts = []
        
        if query:
            parts.append(query)
        
        if user_state:
            if user_state.stage_dropped:
                parts.append(user_state.stage_dropped)
            if user_state.error_code_history:
                parts.extend(user_state.error_code_history)
        
        return ' '.join(parts) if parts else "help troubleshoot issue"
    
    def _keyword_search(self, query: str) -> Dict[str, float]:
        """
        Perform keyword search and return document scores.
        
        Uses TF-IDF-like scoring.
        
        Args:
            query: The search query
            
        Returns:
            Dictionary mapping doc_id to keyword score
        """
        query_words = clean_text_for_search(query).split()
        
        if not query_words:
            return {}
        
        doc_scores: Dict[str, float] = {}
        
        for word in query_words:
            if word in self._keyword_index:
                matching_docs = self._keyword_index[word]
                
                # IDF-like weight (more rare = more important)
                idf = math.log(len(self._documents) / len(matching_docs) + 1)
                
                for doc_id in matching_docs:
                    if doc_id not in doc_scores:
                        doc_scores[doc_id] = 0.0
                    doc_scores[doc_id] += idf
        
        # Normalize scores to 0-1
        if doc_scores:
            max_score = max(doc_scores.values())
            if max_score > 0:
                doc_scores = {
                    doc_id: score / max_score 
                    for doc_id, score in doc_scores.items()
                }
        
        return doc_scores
    
    def _combine_and_rerank(
        self,
        semantic_results: List[Tuple[Document, float]],
        keyword_scores: Dict[str, float],
        user_state: Optional[UserState],
        k: int
    ) -> List[Tuple[Document, float]]:
        """
        Combine semantic and keyword scores with metadata boosts.
        
        Final score = alpha * semantic + beta * keyword + metadata_boost
        """
        # Collect all candidate documents
        all_doc_ids = set()
        
        # From semantic search
        semantic_score_map = {}
        for doc, score in semantic_results:
            all_doc_ids.add(doc.id)
            # Normalize semantic score (cosine similarity can be negative)
            normalized_score = (score + 1) / 2  # Convert [-1,1] to [0,1]
            semantic_score_map[doc.id] = normalized_score
        
        # From keyword search
        for doc_id in keyword_scores:
            all_doc_ids.add(doc_id)
        
        # Calculate combined scores
        results = []
        
        for doc_id in all_doc_ids:
            doc = self._documents.get(doc_id)
            if not doc:
                continue
            
            # Get component scores (default to 0 if not found)
            semantic_score = semantic_score_map.get(doc_id, 0.0)
            keyword_score = keyword_scores.get(doc_id, 0.0)
            
            # Calculate metadata boost
            boost = self._calculate_metadata_boost(doc, user_state)
            
            # Combined score
            final_score = (
                self.alpha * semantic_score +
                self.beta * keyword_score +
                self.metadata_boost * boost
            )
            
            results.append((doc, final_score))
        
        # Sort by score and return top k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]
    
    def _calculate_metadata_boost(
        self, 
        doc: Document, 
        user_state: Optional[UserState]
    ) -> float:
        """
        Calculate metadata-based boost for a document.
        
        Gives higher scores to documents that match user's context.
        """
        if not user_state:
            return 0.0
        
        boost = 0.0
        
        # Boost if stage type matches
        if user_state.stage_dropped:
            normalized_stage = normalize_stage_name(user_state.stage_dropped)
            doc_stage = doc.metadata.get('stage_type', '')
            
            if doc_stage == normalized_stage:
                boost += 1.0
            elif doc_stage == 'generic':
                boost += 0.3
        
        # Boost troubleshooting content
        if doc.metadata.get('topic') == 'troubleshooting':
            boost += 0.5
        
        # Boost FAQ content for question-like queries
        if doc.metadata.get('topic') == 'faq':
            boost += 0.3
        
        # Boost operational rules for timing-related issues
        if user_state.error_code_history:
            for error in user_state.error_code_history:
                if 'NOT_AVAILABLE' in error.upper() or 'UNAVAILABLE' in error.upper():
                    if doc.metadata.get('topic') == 'operational_rules':
                        boost += 0.7
        
        return min(boost, 1.0)  # Cap at 1.0
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """Get a document by ID."""
        return self._documents.get(doc_id)
    
    def get_all_documents(self) -> List[Document]:
        """Get all indexed documents."""
        return list(self._documents.values())

