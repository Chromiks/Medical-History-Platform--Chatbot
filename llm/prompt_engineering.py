# llm/prompt_engineering.py

def augment_prompt(user_input, retrieved_docs, sentiment, query_type):
	"""
	Constructs a prompt using retrieved documents, sentiment, query type, and user input.
	"""
	# Combine documents into context
	context = "\n".join(retrieved_docs)

	# Tone instructions based on sentiment
	tone_map = {
		"POSITIVE": "Respond clearly and supportively.",
		"NEGATIVE": "Respond with empathy and reassurance.",
		"NEUTRAL": "Respond professionally and helpfully.",
	}
	tone_instruction = tone_map.get(sentiment["label"].upper(), "Respond professionally.")

	prompt = f"""
You are a medical assistant helping a patient based on their history and medical knowledge.

Context:
{context}

Sentiment: {sentiment['label']} ({sentiment['score']:.2f})
Query Type: {query_type}
Tone: {tone_instruction}

User Question:
{user_input}

Answer the user clearly and concisely, based on the context above. If unsure, say so.
    """.strip()

	return prompt

def classify_query_type(user_input):
	"""
	Classifies the type of user query.
	"""
	return "Q/A"  # Placeholder for actual classification logic

def extract_sentiment(user_input):
	"""
	Extracts sentiment from user input.
	"""
	return {"label": "NEUTRAL", "score": 0.5}  # Placeholder for actual sentiment analysis logic