import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "contracts"
CHROMA_PERSIST_DIR = PROJECT_ROOT / "data" / "chroma_db"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai") 
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

TEMPERATURE = {
    "orchestrator": 0.1,  # routing decisions must be consistent
    "analysis": 0.2,      # slightly creative for synthesizing answers from multiple clauses
    "risk": 0.1,          # risk flags must be reliable and reproducible
}

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSION = 1536


CHUNK_MAX_TOKENS = 500  
CHUNK_OVERLAP_SENTENCES = 1  

RETRIEVAL_TOP_K = 5          # candidates retrieved before reranking
SIMILARITY_THRESHOLD = 0.3   # minimum cosine similarity to include a result

RERANKING_ENABLED = os.getenv("RERANKING_ENABLED", "true").lower() == "true"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # lightweight cross-encoder
RERANK_TOP_K = 3  # final count after reranking

MAX_CONVERSATION_TURNS = 10


CHROMA_COLLECTION_NAME = "legal_contracts"

DOC_DISPLAY_NAMES = {
    "nda_acme_vendor": "NDA",
    "vendor_services_agreement": "Vendor Services Agreement",
    "service_level_agreement": "SLA",
    "data_processing_agreement": "DPA",
}
