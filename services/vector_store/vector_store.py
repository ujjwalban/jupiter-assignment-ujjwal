"""
Vector Store abstraction layer.

This module provides an abstract interface for vector databases, allowing
easy swapping between in-memory storage, Pinecone, Qdrant, Milvus, pgvector, etc.

To add a new vector store provider:
1. Create a new class that inherits from VectorStore
2. Implement add_documents() and similarity_search() methods
3. Update the dependency injection in main.py

Example for Pinecone:
    import pinecone
    
    class PineconeVectorStore(VectorStore):
        def __init__(self, api_key: str, environment: str, index_name: str):
            pinecone.init(api_key=api_key, environment=environment)
            self.index = pinecone.Index(index_name)
        
        def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
            vectors = [
                (doc.id, emb, {"text": doc.text, **doc.metadata})
                for doc, emb in zip(documents, embeddings)
            ]
            self.index.upsert(vectors=vectors)
        
        def similarity_search(
            self, 
            query_embedding: List[float], 
            k: int = 5,
            filter_dict: Optional[Dict] = None
        ) -> List[Tuple[Document, float]]:
            results = self.index.query(
                vector=query_embedding,
                top_k=k,
                include_metadata=True,
                filter=filter_dict
            )
            return [
                (Document(id=m.id, text=m.metadata['text'], metadata=m.metadata), m.score)
                for m in results.matches
            ]

Example for Qdrant:
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct, VectorParams, Distance
    
    class QdrantVectorStore(VectorStore):
        def __init__(self, url: str, collection_name: str, dimension: int):
            self.client = QdrantClient(url=url)
            self.collection_name = collection_name
            # Create collection if not exists
            self.client.recreate_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE)
            )
        
        def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
            points = [
                PointStruct(
                    id=hash(doc.id) % (2**63),
                    vector=emb,
                    payload={"id": doc.id, "text": doc.text, **doc.metadata}
                )
                for doc, emb in zip(documents, embeddings)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
        
        def similarity_search(...): ...  # Similar implementation
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any
import math

from core.models import Document


class VectorStore(ABC):
    """
    Abstract base class for vector stores.
    
    All vector database providers must implement this interface to be
    compatible with the RAG pipeline.
    """
    
    @abstractmethod
    def add_documents(
        self, 
        documents: List[Document], 
        embeddings: List[List[float]]
    ) -> None:
        """
        Add documents with their embeddings to the vector store.
        
        Args:
            documents: List of Document objects to store
            embeddings: Corresponding embedding vectors for each document
        """
        pass
    
    @abstractmethod
    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """
        Search for the most similar documents to a query embedding.
        
        Args:
            query_embedding: The embedding vector to search against
            k: Number of results to return
            filter_dict: Optional metadata filters (e.g., {"stage_type": "vkyc"})
            
        Returns:
            List of (Document, similarity_score) tuples, sorted by score descending
        """
        pass
    
    def delete_documents(self, document_ids: List[str]) -> None:
        """
        Delete documents by their IDs.
        
        Args:
            document_ids: List of document IDs to delete
        """
        # Default implementation - subclasses should override
        raise NotImplementedError("Delete not implemented for this vector store")
    
    def get_document(self, document_id: str) -> Optional[Document]:
        """
        Retrieve a specific document by ID.
        
        Args:
            document_id: The ID of the document to retrieve
            
        Returns:
            The Document if found, None otherwise
        """
        # Default implementation - subclasses should override
        raise NotImplementedError("Get document not implemented for this vector store")


class InMemoryVectorStore(VectorStore):
    """
    An in-memory vector store using cosine similarity.
    
    This is suitable for:
    - Development and testing
    - Small document collections (< 10,000 documents)
    - Prototyping without external dependencies
    
    For production with larger collections, use Pinecone, Qdrant, or pgvector.
    """
    
    def __init__(self):
        """Initialize empty in-memory storage."""
        self._documents: List[Document] = []
        self._embeddings: List[List[float]] = []
        self._id_to_index: Dict[str, int] = {}
    
    def add_documents(
        self, 
        documents: List[Document], 
        embeddings: List[List[float]]
    ) -> None:
        """
        Add documents with their embeddings to the store.
        
        Args:
            documents: List of Document objects
            embeddings: Corresponding embedding vectors
            
        Raises:
            ValueError: If documents and embeddings count mismatch
        """
        if len(documents) != len(embeddings):
            raise ValueError(
                f"Documents ({len(documents)}) and embeddings ({len(embeddings)}) "
                "count must match"
            )
        
        for doc, emb in zip(documents, embeddings):
            # Check if document already exists (update case)
            if doc.id in self._id_to_index:
                index = self._id_to_index[doc.id]
                self._documents[index] = doc
                self._embeddings[index] = emb
            else:
                # Add new document
                index = len(self._documents)
                self._documents.append(doc)
                self._embeddings.append(emb)
                self._id_to_index[doc.id] = index
    
    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents using cosine similarity.
        
        Args:
            query_embedding: The query vector
            k: Number of results to return
            filter_dict: Optional metadata filters
            
        Returns:
            Top-k (Document, score) tuples sorted by similarity score
        """
        if not self._documents:
            return []
        
        results = []
        for doc, emb in zip(self._documents, self._embeddings):
            # Apply metadata filters if specified
            if filter_dict and not self._matches_filter(doc, filter_dict):
                continue
            
            # Calculate cosine similarity
            score = self._cosine_similarity(query_embedding, emb)
            results.append((doc, score))
        
        # Sort by similarity score (descending) and return top-k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]
    
    def delete_documents(self, document_ids: List[str]) -> None:
        """
        Delete documents by their IDs.
        
        Note: This is O(n) operation. For frequent deletions,
        consider using a production vector store.
        """
        ids_to_delete = set(document_ids)
        
        # Filter out documents to delete
        new_documents = []
        new_embeddings = []
        
        for doc, emb in zip(self._documents, self._embeddings):
            if doc.id not in ids_to_delete:
                new_documents.append(doc)
                new_embeddings.append(emb)
        
        # Rebuild index
        self._documents = new_documents
        self._embeddings = new_embeddings
        self._id_to_index = {doc.id: i for i, doc in enumerate(self._documents)}
    
    def get_document(self, document_id: str) -> Optional[Document]:
        """Retrieve a document by its ID."""
        if document_id in self._id_to_index:
            return self._documents[self._id_to_index[document_id]]
        return None
    
    def get_all_documents(self) -> List[Document]:
        """Return all stored documents."""
        return self._documents.copy()
    
    def count(self) -> int:
        """Return the number of documents in the store."""
        return len(self._documents)
    
    def clear(self) -> None:
        """Clear all documents from the store."""
        self._documents.clear()
        self._embeddings.clear()
        self._id_to_index.clear()
    
    def _matches_filter(self, doc: Document, filter_dict: Dict[str, Any]) -> bool:
        """
        Check if a document matches the filter criteria.
        
        Args:
            doc: The document to check
            filter_dict: Dictionary of field -> value to match
            
        Returns:
            True if document matches all filter conditions
        """
        for key, value in filter_dict.items():
            doc_value = doc.metadata.get(key)
            if isinstance(value, list):
                # Match if doc_value is in the list
                if doc_value not in value:
                    return False
            else:
                # Exact match
                if doc_value != value:
                    return False
        return True
    
    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score between -1 and 1
        """
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")
        
        # Calculate dot product
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        
        # Calculate magnitudes
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))
        
        # Avoid division by zero
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
