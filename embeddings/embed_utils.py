from sentence_transformers import SentenceTransformer
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🧠 Loading model on: {device}")

model = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)

def embed_passage(text: str):
	if not text.startswith("passage:"):
		text = "passage: " + text
	return model.encode(text, convert_to_tensor=True).tolist()

def embed_query(text: str):
	if not text.startswith("query:"):
		text = "query: " + text
	return model.encode(text, convert_to_tensor=True).tolist()
