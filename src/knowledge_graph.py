"""
Knowledge Graph Construction and Management
Extracts entities and relationships from documents
"""

from typing import List, Dict, Tuple
import spacy
import networkx as nx


class KnowledgeGraphBuilder:
    """Build and manage knowledge graph from documents"""
    
    def __init__(self, spacy_model='en_core_web_sm'):
        """Initialize KG builder with spaCy model"""
        try:
            self.nlp = spacy.load(spacy_model)
        except (IOError, OSError) as e:
            print(f"SpaCy model '{spacy_model}' not found. Please download it first:")
            print(f"  python -m spacy download {spacy_model}")
            raise OSError(f"Failed to load spaCy model: {spacy_model}") from e
            
        self.kg = nx.DiGraph()
        self.entity_counts = {}
        
        # Domain-specific terms for AI/ML
        self.ai_terms = [
            'machine learning', 'deep learning', 'neural network', 'artificial intelligence',
            'natural language processing', 'computer vision', 'reinforcement learning',
            'supervised learning', 'unsupervised learning', 'transformer', 'CNN', 'RNN',
            'BERT', 'GPT', 'attention mechanism', 'transfer learning', 'LLM',
            'large language model', 'generative AI', 'convolutional neural network',
            'recurrent neural network', 'neural networks', 'NLP'
        ]
        
    def extract_entities_and_relations(self, text: str, title: str) -> Tuple[List[Dict], List[Dict]]:
        """Extract entities and relationships from text"""
        doc = self.nlp(text)
        
        entities = []
        relations = []
        
        # Extract named entities
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'label': ent.label_,
                'source_doc': title
            })
        
        # Extract AI/ML domain terms
        text_lower = text.lower()
        for term in self.ai_terms:
            if term.lower() in text_lower:
                entities.append({
                    'text': term.title(),
                    'label': 'AI_CONCEPT',
                    'source_doc': title
                })
        
        # Extract relationships using dependency parsing
        for token in doc:
            if token.dep_ == 'nsubj' and token.head.pos_ == 'VERB':
                subject = token.text
                verb = token.head.text
                
                for child in token.head.children:
                    if child.dep_ in ['dobj', 'attr', 'prep']:
                        obj = child.text
                        relations.append({
                            'subject': subject,
                            'predicate': verb,
                            'object': obj,
                            'source_doc': title
                        })
        
        # Extract co-occurrence relationships (entities mentioned near each other)
        entity_positions = [(ent.text, ent.start, ent.end) for ent in doc.ents]
        for i, (ent1, start1, end1) in enumerate(entity_positions):
            for ent2, start2, end2 in entity_positions[i+1:]:
                # If entities are within 50 tokens of each other, they're related
                if abs(start1 - start2) < 50:
                    relations.append({
                        'subject': ent1,
                        'predicate': 'co-occurs with',
                        'object': ent2,
                        'source_doc': title
                    })
        
        return entities, relations
    
    def build_graph(self, documents: List[Dict]) -> nx.DiGraph:
        """Build knowledge graph from documents"""
        all_entities = []
        all_relations = []
        
        # Extract entities and relations
        for doc in documents:
            entities, relations = self.extract_entities_and_relations(
                doc['content'], doc['title']
            )
            all_entities.extend(entities)
            all_relations.extend(relations)
        
        # Add document nodes
        for doc in documents:
            self.kg.add_node(doc['title'], type='document', content=doc['content'][:200])
        
        # Add entity nodes and connect to documents
        for entity in all_entities:
            entity_text = entity['text']
            self.entity_counts[entity_text] = self.entity_counts.get(entity_text, 0) + 1
            
            if not self.kg.has_node(entity_text):
                self.kg.add_node(entity_text, type='entity', label=entity['label'])
            
            if not self.kg.has_edge(entity['source_doc'], entity_text):
                self.kg.add_edge(entity['source_doc'], entity_text, relation='mentions')
        
        # Add relationships between entities
        for rel in all_relations:
            subj = rel['subject']
            obj = rel['object']
            pred = rel['predicate']
            
            if len(subj) > 2 and len(obj) > 2:
                if not self.kg.has_node(subj):
                    self.kg.add_node(subj, type='entity', label='CONCEPT')
                if not self.kg.has_node(obj):
                    self.kg.add_node(obj, type='entity', label='CONCEPT')
                
                if not self.kg.has_edge(subj, obj):
                    self.kg.add_edge(subj, obj, relation=pred)
        
        return self.kg
    
    def get_neighbors(self, entity: str, max_neighbors: int = 3) -> List[Tuple[str, str]]:
        """Get neighbors of an entity in the graph (both outgoing and incoming edges)"""
        if not self.kg.has_node(entity):
            return []
        
        neighbors = []
        
        # Get outgoing edges (successors)
        for neighbor in list(self.kg.successors(entity)):
            edge_data = self.kg.get_edge_data(entity, neighbor)
            relation = edge_data.get('relation', 'related to') if edge_data else 'related to'
            neighbors.append((neighbor, relation))
            if len(neighbors) >= max_neighbors:
                break
        
        # Get incoming edges (predecessors) - this finds documents that mention this entity
        for neighbor in list(self.kg.predecessors(entity)):
            edge_data = self.kg.get_edge_data(neighbor, entity)
            relation = edge_data.get('relation', 'related to') if edge_data else 'mentioned by'
            neighbors.append((neighbor, relation))
            if len(neighbors) >= max_neighbors * 2:  # Allow more to capture documents
                break
        
        return neighbors[:max_neighbors * 2]
    
    def find_connecting_paths(self, entity1: str, entity2: str, max_hops: int = 3, max_paths: int = 10) -> List[List[str]]:
        """
        Find paths connecting two entities in the graph
        Uses BFS to find shortest paths up to max_hops
        """
        if not self.kg.has_node(entity1) or not self.kg.has_node(entity2):
            return []
        
        # Use NetworkX's shortest path algorithms
        try:
            # Find all simple paths up to max_hops length
            paths = []
            for path in nx.all_simple_paths(self.kg, entity1, entity2, cutoff=max_hops):
                paths.append(path)
                if len(paths) >= max_paths:
                    break
            return paths
        except nx.NetworkXNoPath:
            return []
        except Exception:
            return []
    
    def find_paths(self, start_entity: str, max_hops: int = 2, max_paths: int = 100) -> List[List[str]]:
        """
        Find paths from entity within max hops
        Limited to max_paths to prevent exponential growth
        """
        if not self.kg.has_node(start_entity):
            return []
        
        paths = []
        visited = {start_entity}
        
        def dfs(node, path, depth):
            if depth > max_hops or len(paths) >= max_paths:
                return
            
            for neighbor in self.kg.neighbors(node):
                if neighbor not in visited:
                    new_path = path + [neighbor]
                    paths.append(new_path)
                    if len(paths) >= max_paths:
                        return
                    visited.add(neighbor)
                    dfs(neighbor, new_path, depth + 1)
                    visited.remove(neighbor)
        
        dfs(start_entity, [start_entity], 0)
        return paths
    
    def get_stats(self) -> Dict:
        """Get graph statistics"""
        return {
            'num_nodes': self.kg.number_of_nodes(),
            'num_edges': self.kg.number_of_edges(),
            'num_documents': sum(1 for n, d in self.kg.nodes(data=True) if d.get('type') == 'document'),
            'num_entities': sum(1 for n, d in self.kg.nodes(data=True) if d.get('type') == 'entity'),
            'top_entities': sorted(self.entity_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        }
