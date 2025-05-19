from markitdown import MarkItDown
from embeddings.embed_utils import embed_passage
from retriever.vector_store import chroma_client
import fitz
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

def extract_page_map(pdf_path):
    doc = fitz.open(pdf_path)
    page_map = {}
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        page_map[page_num] = text
    return page_map

def attach_metadata_to_chunks(chunks, page_map, source_url, file_name):
    chunk_metadata = []

    for chunk in chunks:
        assigned_page = None
        # Try to match chunk to a page by overlap
        for page_num, page_text in page_map.items():
            if chunk[:50] in page_text:
                assigned_page = page_num
                break

        chunk_metadata.append({
            "text": chunk,
            "metadata": {
                "source": file_name,
                "url": source_url,
                "page": assigned_page or "unknown"
            }
        })

    return chunk_metadata

def index_guidelines():
	md = MarkItDown()
	collection = chroma_client.get_or_create_collection(NAMESPACE)

	for file in os.listdir(INPUT_DIR):
		if file.endswith(".pdf"):
			pdf_path = os.path.join(INPUT_DIR, file)
			print(f"📥 Processing: {file}")
			source_url = URL_MAP.get(file)
			markdown_text = md.convert(pdf_path).text_content
			chunks = chunk_markdown(markdown_text)

			page_map = extract_page_map(pdf_path)
			chunked_docs = attach_metadata_to_chunks(chunks, page_map, source_url, file)

			for i, chunk in enumerate(chunked_docs):
				embedding = embed_passage(chunk["text"])
				collection.add(
					documents=[chunk["text"]],
					embeddings=[embedding],
					ids=[f"{file}_chunk_{i}"],
					metadatas=[chunk["metadata"]],
				)
			print(f"✅ Indexed {len(chunks)} chunks from {file}")

if __name__ == "__main__":
	index_guidelines()
