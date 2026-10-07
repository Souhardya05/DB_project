from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any
from typing_extensions import Annotated
import operator

# ==============================================================================
# 1. GRAPH SCHEMA & ONTOLOGY (PHASE 1)
# ==============================================================================

# Strict ontology to prevent graph bloat and hallucination
EntityType = Literal[
    "Person", "Organization", "Location", "Event", "Concept",
    "Technology", "Product", "Document", "Date", "Unknown"
]

RelationType = Literal[
    "FOUNDED_BY", "WORKS_FOR", "LOCATED_IN", "PARTICIPATED_IN",
    "USES", "PRODUCES", "MENTIONS", "HAPPENED_ON", "RELATED_TO",
    "OWNS", "DEPENDS_ON", "HAS_PART", "CAUSED", "AFFECTS", "SIMILAR_TO"
]

class Entity(BaseModel):
    id: str = Field(
        ..., 
        description="Canonicalized unique identifier for the entity (e.g., lowercase, spaces replaced by underscores)"
    )
    name: str = Field(..., description="Display name of the entity")
    type: EntityType = Field(..., description="Strict type of the entity")
    description: Optional[str] = Field(None, description="Short context about the entity")

class Triple(BaseModel):
    source_entity_id: str = Field(..., description="Canonical ID of the source entity")
    relation: RelationType = Field(..., description="Strict relationship type")
    target_entity_id: str = Field(..., description="Canonical ID of the target entity")
    context: Optional[str] = Field(None, description="Raw text context validating this relationship")

class GraphExtraction(BaseModel):
    entities: List[Entity] = Field(default_factory=list)
    triples: List[Triple] = Field(default_factory=list)

# ==============================================================================
# 2. LANGGRAPH STATE DEFINITION
# ==============================================================================

def merge_list(a: List, b: List) -> List:
    """Reducer for lists in LangGraph state."""
    return a + b

class GraphRAGState(BaseModel):
    # --- Input ---
    query: str
    
    # --- Processing State ---
    extracted_entities: Annotated[List[str], merge_list] = Field(default_factory=list)
    resolved_graph_node_ids: Annotated[List[str], merge_list] = Field(default_factory=list)
    
    # --- Context Gathering ---
    retrieved_chunks: Annotated[List[str], merge_list] = Field(default_factory=list)
    subgraph_triples: Annotated[List[str], merge_list] = Field(default_factory=list)
    
    # --- Caching Layer Hooks (CRITICAL) ---
    cypher_queries_executed: Annotated[List[str], merge_list] = Field(default_factory=list)
    subgraph_hash: Optional[str] = Field(None, description="Deterministic hash of the retrieved subgraph for semantic caching")
    
    # --- Output ---
    final_answer: Optional[str] = None
