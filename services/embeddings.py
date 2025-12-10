"""
Embedding Client abstraction layer.

This module provides an abstract interface for embedding providers, allowing
easy swapping between OpenAI embeddings, HuggingFace, Cohere, or custom models.

To add a new embedding provider:
1. Create a new class that inherits from EmbeddingClient
2. Implement the embed() method
3. Update the dependency injection in main.py

Example for OpenAI:
    from openai import OpenAI
    
    class OpenAIEmbeddingClient(EmbeddingClient):
        def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
            self.client = OpenAI(api_key=api_key)
            self.model = model
            self._dimension = 1536  # OpenAI's default dimension
        
        def embed(self, text: str) -> List[float]:
            response = self.client.embeddings.create(
                model=self.model,
                input=[text]
            )
            return response.data[0].embedding
        
        @property
        def dimension(self) -> int:
            return self._dimension

Example for HuggingFace sentence-transformers:
    from sentence_transformers import SentenceTransformer
    
    class HuggingFaceEmbeddingClient(EmbeddingClient):
        def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
            self.model = SentenceTransformer(model_name)
            self._dimension = self.model.get_sentence_embedding_dimension()
        
        def embed(self, text: str) -> List[float]:
            return self.model.encode(text).tolist()
        
        @property
        def dimension(self) -> int:
            return self._dimension
"""

from abc import ABC, abstractmethod
from typing import List
import hashlib
import math


class EmbeddingClient(ABC):
    """
    Abstract base class for embedding clients.
    
    All embedding providers must implement this interface to be compatible
    with the RAG pipeline.
    """
    
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """
        Generate an embedding vector for the given text.
        
        Args:
            text: The input text to embed
            
        Returns:
            A list of floats representing the embedding vector
        """
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """
        Return the dimension of the embedding vectors.
        
        This is used by the vector store to know the expected size.
        """
        pass
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple texts at once.
        
        Default implementation calls embed() for each text.
        Override this for batched API calls for better performance.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        return [self.embed(text) for text in texts]


class DummyEmbeddingClient(EmbeddingClient):
    """
    A deterministic dummy embedding client using hash-based vectors.
    
    This is useful for:
    - Development and testing without API costs
    - Demonstrating the system architecture
    - Predictable, reproducible embeddings for testing
    
    The embeddings are deterministic - the same text always produces
    the same embedding vector. This is achieved by using a hash of
    the text to seed the vector generation.
    """
    
    def __init__(self, dimension: int = 128):
        """
        Initialize the dummy embedding client.
        
        Args:
            dimension: The size of the embedding vectors to generate
        """
        self._dimension = dimension
    
    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self._dimension
    
    def embed(self, text: str) -> List[float]:
        """
        Generate a deterministic embedding based on text hash.
        
        The embedding is created by:
        1. Hashing the text to get a seed
        2. Using the hash to generate dimension values
        3. Normalizing to unit length for cosine similarity
        
        Args:
            text: The input text to embed
            
        Returns:
            A normalized embedding vector of the configured dimension
        """
        # Normalize text for consistent embeddings
        normalized_text = text.lower().strip()
        
        # Use SHA-256 hash for deterministic seed generation
        text_hash = hashlib.sha256(normalized_text.encode('utf-8')).digest()
        
        # Generate raw embedding values from hash bytes
        raw_embedding = []
        for i in range(self._dimension):
            # Use different parts of the hash (cycle through if needed)
            byte_index = i % len(text_hash)
            # Convert byte to float in range [-1, 1]
            # Add variation based on position
            value = (text_hash[byte_index] / 255.0) * 2 - 1
            # Add position-based variation using sin
            value = value * math.cos(i * 0.1) + math.sin(i * 0.2 + text_hash[(i + 1) % len(text_hash)] * 0.01)
            raw_embedding.append(value)
        
        # Add keyword-based semantic signals for better demo behavior
        raw_embedding = self._add_semantic_signals(raw_embedding, normalized_text)
        
        # Normalize to unit length (for cosine similarity)
        return self._normalize(raw_embedding)
    
    def _add_semantic_signals(self, embedding: List[float], text: str) -> List[float]:
        """
        Add semantic signals based on keywords for better demo behavior.
        
        This makes semantically similar texts have more similar embeddings.
        """
        # Define keyword groups and their embedding dimensions
        keyword_signals = {
            # Stage-related keywords
            'vkyc': (0, 1.5),
            'video kyc': (0, 1.5),
            'video verification': (0, 1.5),
            'ekyc': (10, 1.5),
            'document kyc': (10, 1.5),
            'pan': (10, 1.2),
            'aadhaar': (10, 1.2),
            'otp': (20, 1.5),
            'password': (20, 1.2),
            'activation': (20, 1.2),
            'payment': (30, 1.5),
            'transaction': (30, 1.3),
            'money': (30, 1.2),
            
            # Issue-related keywords
            'error': (40, 1.3),
            'fail': (40, 1.3),
            'failed': (40, 1.3),
            'issue': (40, 1.2),
            'problem': (40, 1.2),
            'timing': (50, 1.3),
            'time': (50, 1.2),
            'hour': (50, 1.2),
            'available': (50, 1.2),
            
            # Action keywords
            'retry': (60, 1.3),
            'fix': (60, 1.3),
            'troubleshoot': (60, 1.3),
            'help': (60, 1.2),
            
            # FAQ keywords
            'faq': (70, 1.3),
            'question': (70, 1.2),
            'common': (70, 1.2),
        }
        
        for keyword, (dim_offset, boost) in keyword_signals.items():
            if keyword in text:
                # Boost a range of dimensions for this keyword
                for i in range(min(dim_offset, len(embedding) - 5), 
                               min(dim_offset + 5, len(embedding))):
                    embedding[i] *= boost
        
        return embedding
    
    def _normalize(self, vector: List[float]) -> List[float]:
        """
        Normalize a vector to unit length.
        
        Args:
            vector: The input vector
            
        Returns:
            The normalized vector
        """
        magnitude = math.sqrt(sum(x * x for x in vector))
        if magnitude == 0:
            return vector
        return [x / magnitude for x in vector]