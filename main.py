from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from workflow import GraphRAGWorkflow
from database import VectorStoreManager, GraphDBManager

app = FastAPI(title="Graph RAG Backend API")

# Mock LLM for instantiation
class MockLLM:
    def invoke(self, prompt):
        class Output:
            content = "Mock LLM Response based on provided context."
        return Output()

# Dependencies
# In production, these should be managed with lifespan events
import os

USE_MOCKS = os.getenv("USE_MOCKS", "1") == "1"

if not USE_MOCKS:
    vector_store = VectorStoreManager()
    graph_db = GraphDBManager()
    from langchain_groq import ChatGroq
    llm = ChatGroq(model="llama-3.1-70b-versatile", temperature=0)
else:
    print("⚠️ Using Mock Databases for API testing. Set USE_MOCKS=0 to connect to real databases.")
    from test_workflow import MockVectorStore, MockGraphDB
    vector_store = MockVectorStore()
    graph_db = MockGraphDB()
    llm = MockLLM()

workflow_engine = GraphRAGWorkflow(llm=llm, vector_store=vector_store, graph_db=graph_db)

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    cypher_executed: list[str]
    retrieved_chunks_count: int
    triples_count: int

@app.post("/rag/query", response_model=QueryResponse)
def execute_graph_rag(req: QueryRequest):
    try:
        # Initial State
        initial_state = {"query": req.query}
        
        # Execute LangGraph Workflow
        result_state = workflow_engine.workflow.invoke(initial_state)
        
        return QueryResponse(
            answer=result_state.get("final_answer", ""),
            cypher_executed=result_state.get("cypher_queries_executed", []),
            retrieved_chunks_count=len(result_state.get("retrieved_chunks", [])),
            triples_count=len(result_state.get("subgraph_triples", []))
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
