from retriever.vector_store import index_documents
from data.patient_records.mock_data import patient_data
from data.medical_knowledge.mock_external import external_medical_facts

# Index patient data
for user_id, docs in patient_data.items():
	index_documents(docs, namespace=user_id)

# Index external knowledge
index_documents(external_medical_facts, namespace="external_medical_knowledge")