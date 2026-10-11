import re
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List, Optional, Literal, TypedDict

EntityType = Literal[
    "Person", "Organization", "Location", "Event", "Concept",
    "Technology", "Product", "Document", "Date", "Unknown"
]

RelationType = Literal[
    "FOUNDED_BY", "WORKS_FOR", "LOCATED_IN", "PARTICIPATED_IN",
    "USES", "PRODUCES", "MENTIONS", "HAPPENED_ON", "RELATED_TO",
    "OWNS", "DEPENDS_ON", "HAS_PART", "CAUSED", "AFFECTS", "SIMILAR_TO"
]

ALLOWED_ENTITY_TYPES = {
    "Person", "Organization", "Location", "Event", "Concept",
    "Technology", "Product", "Document", "Date", "Unknown",
}
ALLOWED_RELATIONS = {
    "FOUNDED_BY", "WORKS_FOR", "LOCATED_IN", "PARTICIPATED_IN", "USES", "PRODUCES",
    "MENTIONS", "HAPPENED_ON", "RELATED_TO", "OWNS", "DEPENDS_ON", "HAS_PART",
    "CAUSED", "AFFECTS", "SIMILAR_TO",
}

# Common variants the model produces -> allowed value
TYPE_MAP = {
    "COMPANY": "Organization", "ORG": "Organization", "INSTITUTION": "Organization",
    "PLACE": "Location", "COUNTRY": "Location", "CITY": "Location",
    "PROCESS": "Concept", "METHOD": "Concept", "IDEA": "Concept", "TECHNIQUE": "Technology",
    "MATERIAL": "Product", "MACHINE": "Product", "DEVICE": "Product", "TOOL": "Technology",
    "YEAR": "Date", "TIME": "Date", "PAPER": "Document", "PEOPLE": "Person",
}

# variant -> (allowed relation, swap source/target?)
RELATION_MAP = {
    "PRODUCED": ("PRODUCES", False),
    "PRODUCED_BY": ("PRODUCES", True),
    "MANUFACTURES": ("PRODUCES", False),
    "MANUFACTURED_BY": ("PRODUCES", True),
    "DEVELOPED": ("PRODUCES", False),
    "DEVELOPED_BY": ("PRODUCES", True),   # "A developed by B" -> B PRODUCES A
    "INVENTED_BY": ("PRODUCES", True),
    "CREATED_BY": ("PRODUCES", True),
    "OWNED_BY": ("OWNS", True),
    "OWN": ("OWNS", False),
    "PART_OF": ("HAS_PART", True),
    "CONTAINS": ("HAS_PART", False),
    "INCLUDES": ("HAS_PART", False),
    "USED_BY": ("USES", True),
    "UTILIZES": ("USES", False),
    "LOCATED_AT": ("LOCATED_IN", False),
    "BASED_IN": ("LOCATED_IN", False),
    "CAUSES": ("CAUSED", False),
    "CAUSED_BY": ("CAUSED", True),
    "EMPLOYED_BY": ("WORKS_FOR", False),
    "FOUNDED": ("FOUNDED_BY", True),
    "OCCURRED_ON": ("HAPPENED_ON", False),
    "SIMILAR": ("SIMILAR_TO", False),
}


def _canonical_id(value: str) -> str:
    return re.sub(r"\s+", "_", str(value).strip().lower())


class Entity(BaseModel):
    id: str = Field(
        ...,
        description="Canonicalized unique identifier for the entity (e.g., lowercase, spaces replaced by underscores)"
    )
    name: str = Field(..., description="Display name of the entity")
    type: EntityType = Field(..., description="Strict type of the entity")
    description: Optional[str] = Field(None, description="Short context about the entity")

    @field_validator("id", mode="before")
    @classmethod
    def normalize_id(cls, v):
        return _canonical_id(v)

    @field_validator("type", mode="before")
    @classmethod
    def normalize_type(cls, v):
        s = str(v).strip()
        if s in ALLOWED_ENTITY_TYPES:
            return s
        if s.title() in ALLOWED_ENTITY_TYPES:
            return s.title()
        return TYPE_MAP.get(s.upper().replace(" ", "_"), "Unknown")


class Triple(BaseModel):
    source_entity_id: str = Field(..., description="Canonical ID of the source entity")
    relation: RelationType = Field(..., description="Strict relationship type")
    target_entity_id: str = Field(..., description="Canonical ID of the target entity")
    context: Optional[str] = Field(None, description="Raw text context validating this relationship")

    @model_validator(mode="before")
    @classmethod
    def normalize_relation(cls, data):
        if not isinstance(data, dict):
            return data
        rel = str(data.get("relation", "")).strip().upper().replace(" ", "_")
        if rel not in ALLOWED_RELATIONS:
            rel, swap = RELATION_MAP.get(rel, ("RELATED_TO", False))
            if swap:
                data["source_entity_id"], data["target_entity_id"] = (
                    data.get("target_entity_id"), data.get("source_entity_id")
                )
        data["relation"] = rel
        for key in ("source_entity_id", "target_entity_id"):
            if data.get(key) is not None:
                data[key] = _canonical_id(data[key])
        return data


class GraphExtraction(BaseModel):
    entities: List[Entity] = Field(default_factory=list)
    triples: List[Triple] = Field(default_factory=list)

    @model_validator(mode="after")
    def drop_dangling_triples(self):
        """Remove triples that reference entities the model didn't list."""
        ids = {e.id for e in self.entities}
        self.triples = [
            t for t in self.triples
            if t.source_entity_id in ids and t.target_entity_id in ids
        ]
        return self


class GraphRAGState(TypedDict, total=False):
    """State passed between nodes in the LangGraph retrieval workflow."""
    query: str
    extracted_entities: List[str]
    retrieved_chunks: List[str]
    source_references: List[str]
    resolved_graph_node_ids: List[str]
    subgraph_triples: List[str]
    cypher_queries_executed: List[str]
    subgraph_hash: str
    final_answer: str
