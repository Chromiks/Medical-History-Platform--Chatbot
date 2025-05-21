from data.patient_records.mock_data import patient_data
from retriever.vector_store import index_documents

# Index patient data
for user_id, docs in patient_data.items():
	index_documents(docs, namespace=user_id)
