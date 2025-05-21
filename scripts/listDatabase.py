import os

from chromadb import PersistentClient
# Load environment variables
from dotenv import load_dotenv

load_dotenv()

client = PersistentClient(path=os.getenv("CHROMA_DB_PATH"))
collection = client.get_or_create_collection("external_who_guidelines")

peek = collection.peek()
print("📂 Peeked:", peek)
