# Add project root to sys.path
import sys

# __import__('pysqlite3')
# sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from data.patient_records.mock_data import patient_data
from retriever.vector_store import index_documents

# Index patient data
for user_id, docs in patient_data.items():
	index_documents(docs, namespace=user_id)
