"""
Simple RAG System Implementation
Vector-based retrieval with embeddings
"""
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from langchain_text_splitters import RecursiveCharacterTextSplitter

class SimpleRAG:
    """Simple RAG system using vector embeddings"""
    
    def __init__(self, embedding_model_name='all-MiniLM-L6-v2', collection_name="simple_rag_docs"):
        """Initialize SimpleRAG with embedding model"""
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.collection = None
        self.collection_name = collection_name
        self.chunks = []
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.Client(Settings(
            is_persistent=False,
            anonymized_telemetry=False
        ))

    def process_documents(self, documents: List[Dict], chunk_size=500, chunk_overlap=50):
        """Process documents into chunks and embeddings"""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        
        self.chunks = []
        for doc in documents:
            text = f"Title: {doc['title']}\n\n{doc['content']}"
            doc_chunks = text_splitter.split_text(text)
            for i, chunk in enumerate(doc_chunks):
                self.chunks.append({
                    'text': chunk,
                    'title': doc['title'],
                    'chunk_id': f"{doc['title']}_chunk_{i}"
                })
        
        # Generate embeddings
        chunk_texts = [chunk['text'] for chunk in self.chunks]
        embeddings = self.embedding_model.encode(chunk_texts, show_progress_bar=True)
        
        # Create vector store
        try:
            self.chroma_client.delete_collection(self.collection_name)
        except NotFoundError:
            # Collection doesn't exist, which is fine
            pass
            
        self.collection = self.chroma_client.create_collection(
            name=self.collection_name,
            metadata={"description": "RAG document collection"}
        )
        
        # Add to vector store
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=chunk_texts,
            ids=[chunk['chunk_id'] for chunk in self.chunks],
            metadatas=[{'title': chunk['title']} for chunk in self.chunks]
        )
        
        return len(self.chunks)

    def query(self, query: str, top_k: int = 3) -> Dict:
        """Query the RAG system"""
        if self.collection is None:
            raise RuntimeError("Collection not initialized. Call process_documents() first.")
            
        # Embed query
        query_embedding = self.embedding_model.encode([query])[0]
        
        # Retrieve documents
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )
        except NotFoundError as e:
            raise RuntimeError("Collection not found. Please call process_documents() first.") from e
        except Exception as e:
            # Check for other error patterns that might indicate collection issues
            error_msg = str(e).lower()
            if "not found" in error_msg or "does not exist" in error_msg:
                raise RuntimeError("Collection not found. Please call process_documents() first.") from e
            raise
            
        retrieved_docs = results['documents'][0]
        retrieved_metadata = results['metadatas'][0]
        
        # Create context
        context = "\n\n".join([
            f"Document {i+1} (from '{meta['title']}'):\n{doc}"
            for i, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_metadata))
        ])
        
        # Generate answer (simulated)
        answer = self._generate_answer(query, context, retrieved_metadata)
        
        return {
            'query': query,
            'answer': answer,
            'retrieved_docs': retrieved_docs,
            'sources': [meta['title'] for meta in retrieved_metadata],
            'method': 'Simple RAG'
        }

    def _generate_answer(self, query: str, context: str, metadata: List[Dict]) -> str:
        """Simulate answer generation from context"""
        sentences = context.split('. ')
        query_lower = query.lower()
        
        # Find relevant sentences
        relevant_sentences = []
        for sent in sentences:
            sent_lower = sent.lower()
            query_terms = query_lower.split()
            if any(term in sent_lower for term in query_terms if len(term) > 3):
                relevant_sentences.append(sent.strip())
        
        # For Simple RAG: Use fewer sentences
        if relevant_sentences:
            answer = ". ".join(relevant_sentences[:3]) + "."
        else:
            answer = ". ".join(sentences[:2]) + "."
            
        # Add sources
        sources = list(set([m['title'] for m in metadata]))
        answer += f"\n\n[Sources: {', '.join(sources)}]"
        
        return answer
