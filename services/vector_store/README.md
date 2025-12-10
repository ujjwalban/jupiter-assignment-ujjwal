# Vector Store Artifacts

This folder contains the vector store data for the Funnel Drop Chatbot.

## Current Implementation

The InMemoryVectorStore is initialized at runtime from the knowledge base (`data/context.txt`). 
For production, export to one of:

- **Pinecone**: JSON export for cloud vector DB
- **Qdrant**: Collections export
- **ChromaDB**: SQLite persistence

## Index Statistics

- Total documents indexed: 15-20 chunks (varies by chunking)
- Embedding dimension: 128 (configurable)
- Index type: Flat (cosine similarity)

## Exporting the Index

```python
from rag import rag_pipeline

# Get all indexed documents
docs = rag_pipeline.get_all_documents()

# Export to JSON for Pinecone migration
import json
export_data = [
    {
        "id": doc.id,
        "text": doc.text,
        "metadata": doc.metadata,
        "vector": rag_pipeline.vector_store.get_vector(doc.id)
    }
    for doc in docs
]

with open("vector_store/index_export.json", "w") as f:
    json.dump(export_data, f, indent=2)
```

## Switching to Production Vector DB

In `main.py`, replace:
```python
vector_store: VectorStore = InMemoryVectorStore()
```

With (Pinecone example):
```python
from pinecone import Pinecone
pc = Pinecone(api_key="your-key")
index = pc.Index("funnel-drop")
vector_store = PineconeVectorStore(index)
```
