from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CHUNKS_DIR = DATA_DIR / "chunks"
CHUNKS_PATH = CHUNKS_DIR / "chunks.jsonl"
SOURCES_PATH = BASE_DIR / "sources.json"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "hutb_campus_qa"
CHROMA_DISTANCE_SPACE = "cosine"  # L2 归一化后 cosine_distance = 1 - cosine_similarity

EMBEDDING_MODEL_NAME = "BAAI/bge-base-zh-v1.5"
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_MODEL_NAME = "qwen3.8-flash"
LLM_ENABLE_THINKING = False  # 仅在 Qwen3.x 混合思考模型上显式关闭思考以降低延迟与成本
LLM_API_KEY_ENV = "DASHSCOPE_API_KEY"

MAX_CHUNK_CHARS = 350
OVERLAP_CHARS = 50
