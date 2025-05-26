import sys

# __import__('pysqlite3')
# sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
from difflib import SequenceMatcher
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import fitz  # PyMuPDF
from markitdown import MarkItDown

from data.metadata.db_utils import get_url
from embeddings.embed_utils import embed_passage
from retriever.vector_store import chroma_client

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR.parent / "data" / "who"
NAMESPACE = "external_who_guidelines"


def chunk_markdown(md_text, max_chars=1500):
	"""
	Split Markdown text into chunks of up to `max_chars`, breaking at line boundaries.
	"""
	sections = md_text.split("\n## ")
	chunks = []
	for section in sections:
		parts = section.strip().split("\n")
		chunk = ""
		for line in parts:
			if len(chunk) + len(line) + 1 <= max_chars:
				chunk += line + "\n"
			else:
				chunks.append(chunk.strip())
				chunk = line + "\n"
		if chunk:
			chunks.append(chunk.strip())
	return chunks


def extract_page_map(pdf_path):
	"""
	Open a PDF and extract text per page, returning a dict {page_num: text}.
	Skips non-existent or empty files and logs errors per page.
	"""
	path = Path(pdf_path)
	if not path.is_file():
		print(f"Skipping {path.name}: not a file or does not exist.")
		return {}
	if path.stat().st_size == 0:
		print(f"Skipping {path.name}: file is empty.")
		return {}

	page_map = {}
	try:
		doc = fitz.open(str(path))
	except Exception as e:
		print(f"Unable to open {path.name}: {e}")
		return page_map

	for i in range(doc.page_count):
		try:
			page = doc.load_page(i)
			text = page.get_text("text")
			page_map[i + 1] = text
		except Exception as e:
			print(f"Error reading page {i + 1} of {path.name}: {e}")
	doc.close()
	return page_map


def attach_metadata_to_chunks(chunks, page_map, source_url, file_name):
	"""
	Attach metadata (source, URL, page) to each text chunk.
	First attempts a fast substring match on the first 100 chars;
	if that fails, falls back to fuzzy matching across pages.
	Always assigns the best candidate.
	"""
	chunk_metadata = []
	for chunk in chunks:
		# Prepare snippet for matching
		snippet = chunk[:100].replace("\n", " ")
		assigned_page = None
		# 1) Fast exact search
		for page_num, page_text in page_map.items():
			if snippet in page_text:
				assigned_page = page_num
				break
		# 2) Fuzzy fallback if no exact match
		if assigned_page is None:
			best_page = None
			best_ratio = 0.0
			for page_num, page_text in page_map.items():
				comparison_text = page_text[: int(len(snippet) * 1.5)]
				ratio = SequenceMatcher(None, snippet, comparison_text).ratio()
				if ratio > best_ratio:
					best_ratio = ratio
					best_page = page_num
			assigned_page = best_page
		# If even fuzzy yields no page, mark unknown
		final_page = assigned_page if assigned_page is not None else "unknown"
		chunk_metadata.append({
			"text": chunk,
			"metadata": {
				"source": file_name,
				"url": source_url,
				"page": final_page
			}
		})
	return chunk_metadata


def index_guidelines():
	md = MarkItDown()
	collection = chroma_client.get_or_create_collection(NAMESPACE)
	total_chunks = 0

	for pdf_path in sorted(INPUT_DIR.glob("*.pdf")):
		name = pdf_path.name
		if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
			print(f"Skipping {name}: not a valid PDF.")
			continue

		print(f"📥 Processing: {name}")
		try:
			markdown_text = md.convert(str(pdf_path)).text_content
		except Exception as e:
			print(f"⚠️ Markdown conversion failed for {name}: {e}")
			continue

		chunks = chunk_markdown(markdown_text)
		page_map = extract_page_map(str(pdf_path))
		chunked_docs = attach_metadata_to_chunks(
			chunks, page_map, get_url(name), name
		)

		# Debug: show first few mappings
		for idx, doc in enumerate(chunked_docs[:5]):
			snippet = doc["text"].split("\n")[0][:80].replace("\n", " ")
			print(f"[VALIDATE] Chunk {idx}: page={doc['metadata']['page']}, '{snippet}...'")

		texts = [d["text"] for d in chunked_docs]
		metadatas = [d["metadata"] for d in chunked_docs]
		ids = [f"{name}_chunk_{i}" for i in range(len(chunked_docs))]

		try:
			embeddings = [embed_passage(text) for text in texts]
		except Exception as e:
			print(f"⚠️ Embedding failed for {name}: {e}")
			continue

		try:
			collection.add(
				documents=texts,
				embeddings=embeddings,
				ids=ids,
				metadatas=metadatas,
			)
		except Exception as e:
			print(f"⚠️ Indexing failed for {name}: {e}")
			continue

		print(f"✅ Indexed {len(chunks)} chunks from {name}")
		total_chunks += len(chunks)

	print(f"Done. Total chunks indexed: {total_chunks}")


if __name__ == "__main__":
	index_guidelines()
