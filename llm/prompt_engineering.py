# llm/prompt_engineering.py
from .sentiment.session_analysis import aggregate_session_emotions, decide_empathy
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
	session_probs = aggregate_session_emotions(user_input, 0.4, 0.4)
	dominant_emotion, score, empathy, second_dominant_emotion, second_dominant_score = decide_empathy(session_probs, 0.6)
	print(f"Dominant Emotion: {dominant_emotion} ({score:.3f})")
	print(f"Second Dominant Emotion: {second_dominant_emotion} ({second_dominant_score:.3f})")
	print(f"Empathy Triggered? {empathy}")
	return {"label": dominant_emotion, "score": score, "empathy": empathy}  # placeholder for actual sentiment analysis logic

print(extract_sentiment( [
		"Look at these results and outline anything that might be wrong.",
		"My Grandmother did have thyroid issues, what should I do now",
		"Are there any symptoms I should be looking out for.",
		"Most days I just feel like I'm failing somehow",
		"I got the call about my latest scans.They said you'd explain it to me. I’ve been scared out of my mind since yesterday",
		"Changes? What kind of changes"
	]))