import os
from dotenv import load_dotenv

# Database & Schema imports
from database import VectorStoreManager, GraphDBManager
from schemas import GraphExtraction

# LangChain & LLM imports
# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import PyPDFLoader
# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pyrefly: ignore [missing-import]
from langchain_openai import ChatOpenAI

# Load env variables
load_dotenv()

USE_MOCKS = os.getenv("USE_MOCKS", "1") == "1"

if not USE_MOCKS:
    vector_store = VectorStoreManager()
    graph_db = GraphDBManager()
else:
    print("⚠️  USE_MOCKS=1 is set. Cannot ingest real PDFs into Mock Databases. Please set USE_MOCKS=0 and start your Docker containers.")
    exit(1)

def ingest_pdf(file_path: str):
    """
    Ingests a real PDF document into Qdrant and Neo4j using LangChain and OpenAI.
    """
    print(f"📄 Loading PDF: {file_path}")
    
    # STEP 1: Read the PDF
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    
    # STEP 2: Chunking
    print("✂️  Chunking document...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_documents(pages)
    
    print(f"✅ Generated {len(chunks)} chunks.")
    
    # STEP 3: Connect Real LLM
    print("🧠 Initializing xAI Grok LLM...")
    
    # We use ChatGoogleGenerativeAI because you provided a Gemini key!
    # pyrefly: ignore [missing-import]
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash-latest",
        temperature=0
    )
    
    # Bind our strict Pydantic ontology directly to the LLM
    structured_llm = llm.with_structured_output(GraphExtraction)
    
    # STEP 4: Process Chunks
    for i, chunk in enumerate(chunks):
        print(f"⚙️  Extracting Graph for chunk {i+1}/{len(chunks)}...")
        
        try:
            # The LLM automatically extracts the Entities and Triples from the paragraph
            extracted_graph: GraphExtraction = structured_llm.invoke(chunk.page_content)
            
            # Skip ingestion if the LLM didn't find any relevant nouns/entities in this chunk
            if not extracted_graph.entities:
                continue
                
            # STEP 5a: Push Entities & Triples to Neo4j
            graph_db.insert_graph_extraction(extracted_graph)
            
            # STEP 5b: Push raw text to Qdrant, linking it to the Neo4j Node IDs
            extracted_node_ids = [entity.id for entity in extracted_graph.entities]
            vector_store.ingest_chunks(
                text_chunks=[chunk.page_content], 
                graph_node_ids=[extracted_node_ids]
            )
            
        except Exception as e:
            print(f"❌ Failed to process chunk {i+1}: {e}")

    print("\n✅ Full PDF Ingestion Complete! The pipeline can now answer questions based on this data.")

if __name__ == "__main__":
    # INSTRUCTIONS:
    # 1. Place a file named 'sample.pdf' in your DB_Project folder
    # 2. Add OPENAI_API_KEY=your_key to your .env file
    # 3. Ensure Docker (Neo4j & Qdrant) is running and USE_MOCKS=0
    # 4. Install requirements: pip install langchain-community langchain-openai pypdf
    # 5. Run this script!
    
    pdf_path = "sample.pdf"
    if os.path.exists(pdf_path):
        ingest_pdf(pdf_path)
    else:
        print(f"⚠️  Please place a '{pdf_path}' in the folder to test ingestion.")
