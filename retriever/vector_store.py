import os

import chromadb
from dotenv import load_dotenv
from config import CHROMA_DB_PATH


from embeddings.embed_utils import embed_passage, embed_query

load_dotenv()

# Initialize ChromaDB client
chroma_client =  chromadb.PersistentClient(path= CHROMA_DB_PATH)
def index_documents(docs, namespace="default"):
	"""
	Index a list of documents into a ChromaDB collection.

	Args:
		docs (list): List of dicts with 'text' and 'metadata'
		namespace (str): Collection name (e.g., 'user_001')
	"""
	collection = chroma_client.get_or_create_collection(namespace)

	for i, doc in enumerate(docs):
		embedding = embed_passage(doc["text"])
		collection.add(
			documents=[doc["text"]],
			embeddings=[embedding],
			ids=[f"{namespace}_{i}"],
			metadatas=[doc["metadata"]],
		)
		print(f"Indexed document {i + 1}/{len(docs)}: {doc['text'][:30]}: namespace={namespace}")

	print(f"✅ Indexed {len(docs)} documents to '{namespace}'")


def retrieve_relevant(query, namespace="default", k=3):
	"""
	Retrieve top-k relevant documents from a namespace using semantic search.

	Args:
		query (str): The search query
		namespace (str): Collection name
		k (int): Number of documents to retrieve

	Returns:
		list of str: Retrieved documents
	"""
	# Embed the query
	query_embedding = embed_query(query)
	collection = chroma_client.get_or_create_collection(namespace)

	results = collection.query(
		query_embeddings=[query_embedding],
		n_results=k
	)

	if results["documents"] and results["documents"][0]:
		return [
			{
				"text": results["documents"][0][i],
				"metadata": results["metadatas"][0][i]
			}
			for i in range(len(results["documents"][0]))
		]
	return []

