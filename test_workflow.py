import pprint
from workflow import GraphRAGWorkflow
from schemas import GraphRAGState

# ==============================================================================
# MOCKS FOR OFFLINE TESTING
# ==============================================================================

class MockLLM:
    def invoke(self, prompt: str):
        class Output:
            content = "This is a mocked, grounded response based on the hybrid context."
        return Output()
        
class MockVectorStore:
    def search(self, query: str, limit: int = 5):
        print(f"[Vector Store] Searching Qdrant for: '{query}'")
        return [
            {
                "text": "OpenAI announced GPT-4 on March 14, 2023.",
                "graph_node_ids": ["openai", "gpt-4"]
            },
            {
                "text": "Sam Altman is the CEO of OpenAI.",
                "graph_node_ids": ["sam_altman", "openai"]
            }
        ]

class MockGraphDB:
    def canonicalize_entity_id(self, entity_name: str) -> str:
        return entity_name.strip().lower().replace(" ", "_")
        
    def fetch_2_hop_subgraph(self, node_ids: list, max_timeout_ms: int = 3000):
        print(f"[Graph DB] Executing Cypher traversal starting from: {node_ids}")
        # Returning mocked triples based on the fetched IDs
        mock_triples = [
            "OpenAI -> PRODUCES -> GPT-4",
            "Sam Altman -> WORKS_FOR -> OpenAI",
            "OpenAI -> LOCATED_IN -> San Francisco"
        ]
        
        # Mocking the generated Cypher
        cypher_query = f"""
        CALL apoc.cypher.runTimeOut(
            "MATCH path = (start:Entity)-[*1..2]-(end:Entity) WHERE start.id IN {node_ids} RETURN path LIMIT 50",
            3000,
            {{node_ids: {node_ids}}}
        ) YIELD value RETURN value.path AS path
        """
        
        import hashlib
        subgraph_hash = hashlib.sha256("".join(sorted(mock_triples)).encode()).hexdigest()
        
        return {
            "triples": mock_triples,
            "hash": subgraph_hash,
            "query_executed": cypher_query.strip()
        }

# ==============================================================================
# EXECUTION SCRIPT
# ==============================================================================

def run_test():
    print("\n" + "="*60)
    print("🚀 STARTING GRAPH RAG WORKFLOW PIPELINE (MOCKED)")
    print("="*60)
    
    workflow_engine = GraphRAGWorkflow(
        llm=MockLLM(),
        vector_store=MockVectorStore(),
        graph_db=MockGraphDB()
    )
    
    # We patch the caching mechanism to just print the cypher instead of executing it against neo4j
    def mock_cache_query(state, answer):
        print("\n[Caching Layer] Intercepted cache write. Would execute Cypher:")
        print("MERGE (q:Query {query_hash: '...'})")
        print("ON CREATE SET q.text = $query_text, q.answer = $answer, q.subgraph_hash = $subgraph_hash")
        print(f"WITH q UNWIND {state.resolved_graph_node_ids} AS entity_id ... MERGE (q)-[:ACCESSED_ENTITY]->(e)")
        
    workflow_engine._cache_query_execution = mock_cache_query

    initial_state = {"query": "Who is the CEO of the company that made GPT-4?"}
    print(f"\n[Input Query]: '{initial_state['query']}'\n")

    # We can stream the LangGraph execution to see the state transitions
    print("--- TRACING LANGGRAPH STATE TRANSITIONS ---")
    for event in workflow_engine.workflow.stream(initial_state):
        for node_name, state_update in event.items():
            print(f"\n🟢 EXECUTED NODE: {node_name}")
            print(f"   Delta State Update:")
            pprint.pprint(state_update, indent=4)
            print("-" * 50)

if __name__ == "__main__":
    run_test()
