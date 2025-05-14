import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from `.env`
load_dotenv()

# Dynamically resolve project root
PROJECT_ROOT = Path(__file__).resolve().parent
print(f"PROJECT_ROOT: {PROJECT_ROOT}")
# Get CHROMA_DB_PATH from .env and resolve ${PROJECT_ROOT}

chroma_env_path = os.getenv("CHROMA_DB_PATH")
print(f"CHROMA_DB_PATH from .env: {chroma_env_path}")
# append PROJECT_ROOT to CHROMA_DB_PATH
CHROMA_DB_PATH = str(Path(str(PROJECT_ROOT) + chroma_env_path).resolve())
print(f"CHROMA_DB_PATH: {CHROMA_DB_PATH}")