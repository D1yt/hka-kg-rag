"""
Evaluation metrics for RAG systems
"""

from typing import List, Dict
import pandas as pd
import numpy as np
import time


def compute_cross_chunk_diversity(chunks: List[str], embedding_model) -> float:
    """Compute cross-chunk diversity as 1 - mean pairwise cosine similarity.

    High diversity (close to 1) means the retrieved chunks cover different aspects.
    Low diversity (close to 0) means the chunks are largely redundant.
    """
    if len(chunks) < 2:
        return 1.0

    embeddings = embedding_model.encode(chunks)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.maximum(norms, 1e-10)
    sim_matrix = normalized @ normalized.T
    n = len(chunks)
    off_diag_mean = (sim_matrix.sum() - n) / (n * (n - 1))
    return float(np.clip(1.0 - off_diag_mean, 0.0, 1.0))


def compute_expected_docs(query: str, kg_builder) -> set:
    """Automatically determine which documents a query should be about using the KG.

    Uses entity extraction (spaCy + AI-term list, same logic as KGEnhancedRAG.query())
    to derive which documents are relevant, then returns that set.  Not circular
    because Simple RAG never consults the KG.
    """
    doc = kg_builder.nlp(query)
    query_entities = [ent.text for ent in doc.ents]

    for term in kg_builder.ai_terms:
        if term in query.lower():
            query_entities.append(term.title())

    expected_docs = set()
    for entity in query_entities:
        if kg_builder.kg.has_node(entity):
            for neighbor in kg_builder.kg.successors(entity):
                if kg_builder.kg.nodes[neighbor].get('type') == 'document':
                    expected_docs.add(neighbor)
            for neighbor in kg_builder.kg.predecessors(entity):
                if kg_builder.kg.nodes[neighbor].get('type') == 'document':
                    expected_docs.add(neighbor)

    return expected_docs


class RAGEvaluator:
    """Evaluate and compare RAG systems"""

    def __init__(self, embedding_model=None, kg_builder=None):
        self.results = []
        self.embedding_model = embedding_model
        self.kg_builder = kg_builder

    def compare_systems(self, simple_rag, kg_rag, queries: List[str], simple_rag_configs: List[Dict] = None) -> List[Dict]:
        """Run multiple RAG systems on queries and collect results

        Args:
            simple_rag: SimpleRAG instance
            kg_rag: KGEnhancedRAG instance
            queries: List of query strings
            simple_rag_configs: List of dicts with 'top_k' and 'label' keys for multiple Simple RAG comparisons
                               e.g., [{'top_k': 3, 'label': 'Simple RAG (k=3)'}, {'top_k': 5, 'label': 'Simple RAG (k=5)'}]
                               If None, defaults to single config with top_k=3
        """
        if simple_rag_configs is None:
            simple_rag_configs = [{'top_k': 3, 'label': 'Simple RAG (k=3)'}]

        # Store references needed for metric computation in calculate_metrics()
        if self.embedding_model is None:
            self.embedding_model = simple_rag.embedding_model
        if self.kg_builder is None:
            self.kg_builder = kg_rag.kg_builder

        comparison_results = []

        for query in queries:
            result = {'query': query}

            # Run Simple RAG with different top_k configurations
            for config in simple_rag_configs:
                top_k = config['top_k']
                label = config['label']

                start_time = time.time()
                simple_result = simple_rag.query(query, top_k=top_k)
                simple_time = time.time() - start_time

                result[f'{label}_answer'] = simple_result['answer']
                result[f'{label}_sources'] = simple_result['sources']
                result[f'{label}_retrieved_docs'] = simple_result['retrieved_docs']
                result[f'{label}_time'] = simple_time

            # KG-Enhanced RAG
            start_time = time.time()
            kg_result = kg_rag.query(query)
            kg_time = time.time() - start_time

            result['kg_answer'] = kg_result['answer']
            result['kg_sources'] = kg_result['sources']
            result['kg_entities'] = kg_result['kg_entities']
            result['kg_insights'] = len(kg_result['kg_context'])
            result['kg_time'] = kg_time
            result['kg_retrieved_docs'] = kg_result['retrieved_docs']
            result['kg_additional_chunks'] = kg_result.get('kg_additional_chunks', [])
            result['kg_related_docs'] = kg_result.get('kg_related_docs', [])

            comparison_results.append(result)

        self.results = comparison_results
        self.simple_rag_configs = simple_rag_configs
        return comparison_results

    def calculate_metrics(self) -> pd.DataFrame:
        """Calculate retrieval evaluation metrics"""
        if not self.results:
            return pd.DataFrame()

        metrics = []

        for r in self.results:
            metric = {
                'Query': r['query'][:50] + '...' if len(r['query']) > 50 else r['query'],
            }

            # Compute expected docs for Document Coverage (if kg_builder available)
            expected_docs = set()
            if self.kg_builder is not None:
                expected_docs = compute_expected_docs(r['query'], self.kg_builder)

            # Add metrics for each Simple RAG configuration
            for config in self.simple_rag_configs:
                label = config['label']
                # Number of unique sources
                metric[f'{label}_Sources'] = len(set(r[f'{label}_sources']))
                # Response time
                metric[f'{label}_Time_ms'] = r[f'{label}_time'] * 1000
                # Cross-Chunk Diversity (requires embedding model)
                if self.embedding_model is not None:
                    chunks = r.get(f'{label}_retrieved_docs', [])
                    metric[f'{label}_Diversity'] = compute_cross_chunk_diversity(chunks, self.embedding_model)
                # Document Coverage via KG oracle (requires kg_builder)
                if self.kg_builder is not None:
                    retrieved = set(r.get(f'{label}_sources', []))
                    metric[f'{label}_Coverage'] = len(retrieved & expected_docs) / max(len(expected_docs), 1)

            # KG-Enhanced RAG metrics
            metric['KG_Sources'] = len(set(r['kg_sources']))
            metric['KG_Time_ms'] = r['kg_time'] * 1000
            metric['KG_Entities'] = len(r['kg_entities'])
            metric['KG_Insights'] = r['kg_insights']
            # Cross-Chunk Diversity for KG-RAG (vector chunks + KG-discovered chunks)
            if self.embedding_model is not None:
                kg_chunks = r.get('kg_retrieved_docs', []) + r.get('kg_additional_chunks', [])
                metric['KG_Diversity'] = compute_cross_chunk_diversity(kg_chunks, self.embedding_model)
            # Document Coverage for KG-RAG
            if self.kg_builder is not None:
                kg_sources = set(r.get('kg_sources', []))
                metric['KG_Coverage'] = len(kg_sources & expected_docs) / max(len(expected_docs), 1)
            # KG Discovery Rate: share of KG-RAG sources found exclusively via the graph
            kg_related = set(r.get('kg_related_docs', []))
            first_label = self.simple_rag_configs[0]['label']
            vector_sources = set(r.get(f'{first_label}_sources', []))
            kg_only = kg_related - vector_sources
            metric['KG_Discovery_Rate'] = len(kg_only) / max(len(kg_related), 1)

            metrics.append(metric)

        return pd.DataFrame(metrics)

    def get_summary(self) -> Dict:
        """Get summary statistics"""
        if not self.results:
            return {}

        metrics_df = self.calculate_metrics()
        summary = {}

        # Add summary for each Simple RAG configuration
        for config in self.simple_rag_configs:
            label = config['label']
            summary[f'avg_{label}_sources'] = metrics_df[f'{label}_Sources'].mean()
            summary[f'avg_{label}_time'] = metrics_df[f'{label}_Time_ms'].mean()
            if f'{label}_Diversity' in metrics_df.columns:
                summary[f'avg_{label}_diversity'] = metrics_df[f'{label}_Diversity'].mean()
            if f'{label}_Coverage' in metrics_df.columns:
                summary[f'avg_{label}_coverage'] = metrics_df[f'{label}_Coverage'].mean()

        # Backward compatibility: Add 'simple' keys for the default config (first one)
        if len(self.simple_rag_configs) >= 1:
            first_label = self.simple_rag_configs[0]['label']
            summary['avg_simple_sources'] = metrics_df[f'{first_label}_Sources'].mean()
            summary['avg_simple_time'] = metrics_df[f'{first_label}_Time_ms'].mean()
            if f'{first_label}_Diversity' in metrics_df.columns:
                summary['avg_simple_diversity'] = metrics_df[f'{first_label}_Diversity'].mean()
            if f'{first_label}_Coverage' in metrics_df.columns:
                summary['avg_simple_coverage'] = metrics_df[f'{first_label}_Coverage'].mean()

        # KG-Enhanced RAG summary
        summary['avg_kg_sources'] = metrics_df['KG_Sources'].mean()
        summary['avg_kg_time'] = metrics_df['KG_Time_ms'].mean()
        summary['avg_kg_entities'] = metrics_df['KG_Entities'].mean()
        summary['avg_kg_insights'] = metrics_df['KG_Insights'].mean()
        if 'KG_Diversity' in metrics_df.columns:
            summary['avg_kg_diversity'] = metrics_df['KG_Diversity'].mean()
        if 'KG_Coverage' in metrics_df.columns:
            summary['avg_kg_coverage'] = metrics_df['KG_Coverage'].mean()
        if 'KG_Discovery_Rate' in metrics_df.columns:
            summary['avg_kg_discovery_rate'] = metrics_df['KG_Discovery_Rate'].mean()

        return summary
    
    def print_comparison(self, query_idx: int = 0):
        """Print detailed comparison for a specific query"""
        if not self.results or query_idx >= len(self.results):
            print("No results available")
            return
        
        r = self.results[query_idx]
        
        print("=" * 80)
        print(f"Query: {r['query']}")
        print("=" * 80)
        
        # Print each Simple RAG configuration
        for config in self.simple_rag_configs:
            label = config['label']
            print(f"\n[{label.upper()}] ({r[f'{label}_time']:.3f}s)")
            print(f"Answer: {r[f'{label}_answer'][:300]}...")
            print(f"Sources: {', '.join(r[f'{label}_sources'][:3])}")
        
        print(f"\n[KG-ENHANCED RAG] ({r['kg_time']:.3f}s)")
        print(f"Answer: {r['kg_answer'][:300]}...")
        print(f"Query Entities: {r['kg_entities']}")
        print(f"KG Insights: {r['kg_insights']} relationships found")
        print(f"Sources: {', '.join(r['kg_sources'][:3])}")
        
        print("=" * 80)
