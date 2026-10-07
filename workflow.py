from typing import Dict, Any, List
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
import json

from schemas import GraphRAGState, GraphExtraction
from database import VectorStoreManager, GraphDBManager

# Assuming an initialized LLM client (e.g., via langchain_openai or similar)
# For the sake of architecture demonstration, we mock the LLM calls.

# ==============================================================================
# PHASE 1: DATA EXTRACTION NODE (For Ingestion Pipeline - separate workflow usually)
# ==============================================================================
def extract_graph_from_text(text: str, llm) -> GraphExtraction:
    """
    Uses LLM structured output to extract strictly conforming to Pydantic schema.
    """
    # Pseudo-code for LLM structured output parsing
    # structured_llm = llm.with_structured_output(GraphExtraction)
    # return structured_llm.invoke(text)
    pass


# ==============================================================================
# PHASE 3 & 4: HYBRID RETRIEVAL PIPELINE (LangGraph Nodes)
# ==============================================================================

class GraphRAGWorkflow:
    def __init__(self, llm, vector_store: VectorStoreManager, graph_db: GraphDBManager):
        self.llm = llm
        self.vector_store = vector_store
        self.graph_db = graph_db
        self.workflow = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(GraphRAGState)
        
        # Add Nodes
        workflow.add_node("ner_extraction", self.node_a_ner)
        workflow.add_node("vector_linking", self.node_b_vector_linking)
        workflow.add_node("graph_traversal", self.node_c_graph_traversal)
        workflow.add_node("context_synthesis", self.node_d_context_synthesis)
        
        # Define Edges
        workflow.set_entry_point("ner_extraction")
        workflow.add_edge("ner_extraction", "vector_linking")
        workflow.add_edge("vector_linking", "graph_traversal")
        workflow.add_edge("graph_traversal", "context_synthesis")
        workflow.add_edge("context_synthesis", END)
        
        return workflow.compile()

    def node_a_ner(self, state: GraphRAGState) -> Dict[str, Any]:
        """Node A: Extract Entities from the user's query."""
        # Define a simple schema for query extraction
        class QueryEntities(BaseModel):
            entities: List[str] = Field(description="List of exact entity names mentioned in the query")
            
        # Mock LLM call
        # extracted = self.llm.with_structured_output(QueryEntities).invoke(state.query)
        extracted_entities = ["ExampleEntity1", "ExampleEntity2"] # Mocked
        
        # Canonicalize to match DB storage format
        canonical_entities = [self.graph_db.canonicalize_entity_id(e) for e in extracted_entities]
        
        return {"extracted_entities": canonical_entities}

    def node_b_vector_linking(self, state: GraphRAGState) -> Dict[str, Any]:
        """Node B: Query Qdrant to recall raw chunks AND resolve query entities to graph_node_id."""
        
        # Search Vector DB
        hits = self.vector_store.search(state.query, limit=5)
        
        retrieved_chunks = []
        resolved_ids = set()
        
        for hit in hits:
            retrieved_chunks.append(hit.get("text"))
            # The Qdrant payload MUST include graph_node_ids
            linked_ids = hit.get("graph_node_ids", [])
            for node_id in linked_ids:
                resolved_ids.add(node_id)
                
        # Also forcefully add the query entities we extracted in Node A
        resolved_ids.update(state.extracted_entities)
        
        return {
            "retrieved_chunks": retrieved_chunks,
            "resolved_graph_node_ids": list(resolved_ids)
        }

    def node_c_graph_traversal(self, state: GraphRAGState) -> Dict[str, Any]:
        """Node C: Execute Cypher query to fetch 2-hop context around resolved node IDs."""
        if not state.resolved_graph_node_ids:
            return {"subgraph_triples": [], "cypher_queries_executed": []}
            
        result = self.graph_db.fetch_2_hop_subgraph(state.resolved_graph_node_ids)
        
        return {
            "subgraph_triples": result["triples"],
            "cypher_queries_executed": [result["query_executed"]],
            "subgraph_hash": result["hash"]  # Used later for the Caching layer
        }

    def node_d_context_synthesis(self, state: GraphRAGState) -> Dict[str, Any]:
        """Node D: Combine Vector chunks and serialized graph triples into Final LLM Prompt."""
        
        prompt_template = f"""
        You are an expert answering questions based strictly on the provided context.
        
        Question: {state.query}
        
        --- VECTOR CONTEXT (Semantic Chunks) ---
        {" ".join(state.retrieved_chunks)}
        
        --- GRAPH CONTEXT (Knowledge Triples) ---
        {" || ".join(state.subgraph_triples)}
        
        Synthesize the final answer:
        """
        
        # Mock LLM generation
        # final_answer = self.llm.invoke(prompt_template).content
        final_answer = "This is the synthesized grounded generation based on Graph and Vector context."
        
        # ==============================================================================
        # PHASE 5: CACHING LAYER HOOKS (Foresight Implementation)
        # ==============================================================================
        # Here we demonstrate how the query itself could be logged into Neo4j
        # linked to the entities it hit, enabling semantic caching later.
        self._cache_query_execution(state, final_answer)
        
        return {"final_answer": final_answer}

    def _cache_query_execution(self, state: GraphRAGState, answer: str):
        """
        Background caching layer: Logs the User Query as a node in Neo4j,
        linking it to the Entity nodes that were retrieved.
        """
        if not hasattr(self.graph_db, 'driver'):
            print("[Caching Layer] Mock DB detected. Skipping caching Cypher execution.")
            return
        query_cache_cypher = """
        // Create Query Node
        MERGE (q:Query {query_hash: $query_hash})
        ON CREATE SET q.text = $query_text, q.answer = $answer, q.subgraph_hash = $subgraph_hash
        WITH q
        
        // Link to hit entities
        UNWIND $hit_entity_ids AS entity_id
        MATCH (e:Entity {id: entity_id})
        MERGE (q)-[:ACCESSED_ENTITY]->(e)
        """
        
        import hashlib
        query_hash = hashlib.sha256(state.query.encode()).hexdigest()
        
        with self.graph_db.driver.session() as session:
            session.run(
                query_cache_cypher, 
                query_hash=query_hash,
                query_text=state.query,
                answer=answer,
                subgraph_hash=state.subgraph_hash,
                hit_entity_ids=state.resolved_graph_node_ids
            )
