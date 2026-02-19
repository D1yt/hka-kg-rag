"""
Knowledge Graph-Enhanced RAG System
Combines vector retrieval with knowledge graph traversal
"""
from typing import List, Dict
from rag_system import SimpleRAG
from knowledge_graph import KnowledgeGraphBuilder
from chromadb.errors import NotFoundError

class KGEnhancedRAG(SimpleRAG):
    """RAG system enhanced with knowledge graph"""
    
    def __init__(self, embedding_model_name='all-MiniLM-L6-v2', spacy_model='en_core_web_sm'):
        """Initialize KG-Enhanced RAG"""
        # Use a different collection name to avoid conflict with SimpleRAG
        super().__init__(embedding_model_name, collection_name="kg_rag_docs")
        self.kg_builder = KnowledgeGraphBuilder(spacy_model)
        self.nlp = self.kg_builder.nlp
        
    def process_documents(self, documents: List[Dict], chunk_size=500, chunk_overlap=50):
        """Process documents for both vector store and knowledge graph"""
        # Process for vector store (parent class)
        num_chunks = super().process_documents(documents, chunk_size, chunk_overlap)
        
        # Build knowledge graph
        self.kg_builder.build_graph(documents)
        
        return num_chunks

    def query(self, query: str, top_k: int = 3) -> Dict:
        """Query with KG enhancement"""
        if self.collection is None:
            raise RuntimeError("Collection not initialized. Call process_documents() first.")
            
        # Step 1: Vector retrieval (same as simple RAG)
        query_embedding = self.embedding_model.encode([query])[0]
        
        try:
            vector_results = self.collection.query(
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
            
        retrieved_docs = vector_results['documents'][0]
        retrieved_metadata = vector_results['metadatas'][0]
        
        # Step 2: Extract entities from query (enhanced)
        query_doc = self.nlp(query)
        query_entities = [ent.text for ent in query_doc.ents]
        
        # Check for AI concepts in query
        query_lower = query.lower()
        for term in self.kg_builder.ai_terms:
            if term in query_lower:
                query_entities.append(term.title())
        
        # Also extract important nouns and proper nouns from query
        for token in query_doc:
            if token.pos_ in ['PROPN', 'NOUN'] and len(token.text) > 3:
                if token.text not in query_entities:
                    query_entities.append(token.text)
        
        # Step 3: Multi-hop knowledge graph traversal
        kg_context = []
        related_docs = set()
        connection_paths = []
        
        # For each entity pair in the query, find connecting paths
        if len(query_entities) >= 2:
            for i, entity1 in enumerate(query_entities):
                for entity2 in query_entities[i+1:]:
                    paths = self.kg_builder.find_connecting_paths(entity1, entity2, max_hops=3, max_paths=5)
                    for path in paths:
                        if len(path) > 2:  # Multi-hop path
                            path_desc = " → ".join(path[:5])  # Limit display
                            connection_paths.append(f"Connection: {path_desc}")
                            # Extract document nodes from path
                            for node in path:
                                node_data = self.kg_builder.kg.nodes.get(node, {})
                                if node_data.get('type') == 'document':
                                    related_docs.add(node)
        
        # Also get immediate neighbors for all entities
        for entity in query_entities:
            neighbors = self.kg_builder.get_neighbors(entity, max_neighbors=10)
            for neighbor, relation in neighbors:
                node_data = self.kg_builder.kg.nodes.get(neighbor, {})
                if node_data.get('type') == 'document':
                    related_docs.add(neighbor)
                    kg_context.append(f"'{entity}' mentioned in: {neighbor}")
                else:
                    kg_context.append(f"'{entity}' {relation} '{neighbor}'")
                    # Also check if this neighbor connects to documents (2-hop)
                    neighbor_neighbors = self.kg_builder.get_neighbors(neighbor, max_neighbors=5)
                    for nn, nn_rel in neighbor_neighbors:
                        nn_data = self.kg_builder.kg.nodes.get(nn, {})
                        if nn_data.get('type') == 'document':
                            related_docs.add(nn)
                            kg_context.append(f"'{entity}' → '{neighbor}' connects to document: {nn}")
        
        # Add connection paths to context
        if connection_paths:
            kg_context.extend(connection_paths)
                    
        # Step 4: Enrich with documents discovered through graph
        # Add snippets from KG-discovered documents not in top vector results
        vector_doc_titles = {meta['title'] for meta in retrieved_metadata}
        additional_context = []
        kg_discovered_count = 0
        
        kg_additional_chunks = []
        for doc_title in related_docs:
            if doc_title not in vector_doc_titles:
                kg_discovered_count += 1
                node_data = self.kg_builder.kg.nodes.get(doc_title, {})
                content_snippet = node_data.get('content', '')
                if content_snippet:
                    additional_context.append(f"From KG-discovered '{doc_title}':\n{content_snippet}...")
                    kg_additional_chunks.append(content_snippet)
        
        # Step 5: Combine contexts
        vector_context = "\n\n".join([
            f"Document {i+1} (from '{meta['title']}'):\n{doc}"
            for i, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_metadata))
        ])
        
        # Enrich metadata with KG-discovered documents
        enriched_metadata = list(retrieved_metadata)
        kg_discovered_docs = []
        for doc_title in related_docs:
            if doc_title not in vector_doc_titles:
                enriched_metadata.append({'title': doc_title, 'source': 'kg_discovery'})
                kg_discovered_docs.append(doc_title)
        
        # Track stats
        total_entities_found = len(query_entities)
        total_docs_found = len(enriched_metadata)
        total_kg_discovered = len(kg_discovered_docs)
        
        if kg_context:
            kg_context_str = "\n\nKnowledge Graph Insights:\n" + "\n".join(kg_context[:15])  # Limit to 15 most relevant
        else:
            kg_context_str = "\n\nKnowledge Graph: No direct entity matches found."
        
        if additional_context:
            kg_context_str += "\n\nAdditional Context from Graph Traversal:\n" + "\n\n".join(additional_context[:2])
            
        combined_context = vector_context + kg_context_str
        
        # Step 6: Generate answer using enriched metadata
        answer = self._generate_answer(query, combined_context, enriched_metadata)
        
        # Add note about KG-discovered documents
        if kg_discovered_docs:
            answer += f"\n\n[KG discovered connections through: {', '.join(kg_discovered_docs[:3])}]"
            
        return {
            'query': query,
            'answer': answer,
            'retrieved_docs': retrieved_docs,
            'kg_additional_chunks': kg_additional_chunks,
            'sources': [meta['title'] for meta in enriched_metadata],  # Include KG-discovered docs
            'kg_entities': query_entities,
            'kg_related_docs': list(related_docs),
            'kg_context': kg_context,
            'kg_paths': connection_paths,
            'method': 'KG-Enhanced RAG'
        }

    def _generate_answer(self, query: str, context: str, metadata: List[Dict]) -> str:
        """Generate answer using KG-enhanced context
        
        Overrides parent method to utilize KG insights and paths
        """
        sentences = context.split('. ')
        query_lower = query.lower()
        
        # Find relevant sentences
        relevant_sentences = []
        kg_insights = []
        
        for sent in sentences:
            sent_lower = sent.lower()
            query_terms = query_lower.split()
            
            # Separate KG insights from regular content
            if "knowledge graph" in sent_lower or "connection:" in sent_lower or "mentioned in:" in sent_lower:
                kg_insights.append(sent.strip())
            elif any(term in sent_lower for term in query_terms if len(term) > 3):
                relevant_sentences.append(sent.strip())
        
        # Build comprehensive answer using both vector and KG content
        answer_parts = []
        
        # Main content from relevant sentences (use more than Simple RAG's 3)
        if relevant_sentences:
            answer_parts.append(". ".join(relevant_sentences[:6]) + ".")
        else:
            answer_parts.append(". ".join(sentences[:3]) + ".")
        
        # Add KG-discovered connections if available
        if kg_insights:
            # Extract connection paths
            connection_insights = [ins for ins in kg_insights if "connection:" in ins.lower()]
            entity_insights = [ins for ins in kg_insights if "mentioned in:" in ins.lower() or "related to" in ins.lower()]
            
            if connection_insights:
                answer_parts.append(f"\n\nKnowledge Graph Analysis: {connection_insights[0]}")
                if len(connection_insights) > 1:
                    answer_parts.append(f" Additionally, {connection_insights[1].lower()}")
            
            # Add key entity relationships
            if entity_insights and len(entity_insights) >= 2:
                answer_parts.append(f"\n\nKey Relationships: {'; '.join(entity_insights[:3])}.")
        
        answer = "".join(answer_parts)
            
        # Add sources
        sources = list(set([m['title'] for m in metadata]))
        answer += f"\n\n[Sources: {', '.join(sources)}]"
        
        return answer
    
    def get_kg_stats(self) -> Dict:
        """Get knowledge graph statistics"""
        return self.kg_builder.get_stats()
