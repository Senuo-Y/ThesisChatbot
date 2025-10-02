from dotenv import load_dotenv
import os

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

SESSION_VARIABLES = {
    "chat_history": [],
    "embeddings_model": [],
    "embeddings": None,
    "chroma_collection": None
}

DATA_PATH = "data/"