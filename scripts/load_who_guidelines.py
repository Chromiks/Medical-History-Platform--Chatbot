from markitdown import MarkItDown
from embeddings.embed_utils import embed_passage
from retriever.vector_store import chroma_client
import os

INPUT_DIR = "../data/who/"
NAMESPACE = "external_who_guidelines"

def extract_markdown_text(pdf_path):
	md = MarkItDown()
	result = md.convert(pdf_path)
	return result.text_content

def chunk_markdown(md_text, max_chars=1500):
	sections = md_text.split("\n## ")  # split on Markdown section headers
	chunks = []
	for section in sections:
		parts = section.strip().split("\n")
		chunk = ""
		for line in parts:
			if len(chunk) + len(line) < max_chars:
				chunk += line + "\n"
			else:
				chunks.append(chunk.strip())
				chunk = line + "\n"
		if chunk:
			chunks.append(chunk.strip())
	return chunks

def index_guidelines():
	md = MarkItDown()
	collection = chroma_client.get_or_create_collection(NAMESPACE)

	for file in os.listdir(INPUT_DIR):
		if file.endswith(".pdf"):
			pdf_path = os.path.join(INPUT_DIR, file)
			print(f"📥 Processing: {file}")
			text = md.convert(pdf_path).text_content
			chunks = chunk_markdown(text)

			for i, chunk in enumerate(chunks):
				embedding = embed_passage(chunk)
				collection.add(
					documents=[chunk],
					embeddings=[embedding],
					ids=[f"{file}_chunk_{i}"],
					metadatas=[{"source": file, "chunk": i}]
				)
			print(f"✅ Indexed {len(chunks)} chunks from {file}")

if __name__ == "__main__":
	index_guidelines()
