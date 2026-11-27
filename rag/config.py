import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / 'v.env', override=False)
DOCS = ROOT / 'data' / 'docs'
DB = ROOT / 'chroma_db'
README = ROOT / 'README.md'
COLLECTION = 'python_rag_v1'
EMBED_MODEL = 'BAAI/bge-small-en-v1.5'
CHUNK_SIZE = 350
OVERLAP = 60
TOP_K = 4
LLM_MODEL = os.getenv('LLM_MODEL', 'openai/gpt-oss-20b')
LLM_BASE_URL = os.getenv('LLM_BASE_URL', 'https://api.groq.com/openai/v1')


def api_key():
    key = os.getenv('GROQ_API_KEY', '').strip()
    if not key or key.lower() in {'your_api_key_here', 'your_actual_key_here', 'replace_me', 'placeholder'}:
        raise ValueError('Set GROQ_API_KEY in your local v.env file before calling the LLM.')
    return key
