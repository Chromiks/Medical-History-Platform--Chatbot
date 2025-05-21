# llm/prompt_engineering.py
from .sentiment.session_analysis import aggregate_session_emotions, decide_empathy
def augment_prompt(user_input, retrieved_docs, sentiment, empathy, query_type, reasoning):
	"""
	Constructs a prompt using retrieved documents, sentiment, query type, and user input,
	with structured reasoning and instructions for analysis.
	"""

	# Combine documents into context
	context = "\n".join(retrieved_docs)
	# Tone instructions based on sentiment
	if empathy["empathy"]:
		tone_map = {
			"sadness": "Speak gently, acknowledge the user's feelings, and offer emotional support. help them feel understood.",
			"fear": "Be calming and reassuring. Help reduce anxiety and offer clear next steps.",
			"anger": "Remain calm and respectful. Show understanding and offer constructive help. Avoid escalating the situation.",
		}
		tone_instruction = tone_map.get(sentiment["label"].upper(), "Use a professional tone.")
	else:
		tone_instruction = "Use a professional and informative tone and maintain a clear and supportive tone."

	# Reasoning instructions
	if reasoning:
		prompt = f"""
	You are a helpful and knowledgeable medical assistant. Your job is to assist a patient using the information provided from their medical history and relevant external knowledge.

	Analyze the provided context and do the following:
	1. List any medically relevant details about the patient or case found in the context.
	2. Based on these details, think step-by-step and explain the condition or answer the user's question in a clear and logical manner.
	3. If appropriate, suggest any next actions or recommendations the user should consider.
	4. If the context does not provide enough information, state that explicitly.

	Always respond in the following order:
	- Relevant Patient Details (if available)
	- Step-by-Step Reasoning
	- Suggested Actions (if applicable)

	Use the tone specified.

	---
	Context:
	{context}

	Sentiment: {sentiment['label']} ({sentiment['score']:.2f})
	Query Type: {query_type}
	Tone: {tone_instruction}
	---

	User Question:
	{user_input}

	Response:
		""".strip()
	else:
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