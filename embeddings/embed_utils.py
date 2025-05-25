# load environment variables
import os

import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# Get Hugging Face token from environment variables
hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🧠 Loading model on: {device}")

model = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device, use_auth_token=hf_token)


def embed_passage(text: str):
	if not text.startswith("passage:"):
		text = "passage: " + text
	return model.encode(text, convert_to_tensor=True).tolist()


def embed_query(text: str):
	if not text.startswith("query:"):
		text = "query: " + text
	return model.encode(text, convert_to_tensor=True).tolist()
