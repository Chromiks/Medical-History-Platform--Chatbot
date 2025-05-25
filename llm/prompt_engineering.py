# llm/prompt_engineering.py
from .sentiment.config import id2label
from .sentiment.fusion import predict_emotion_and_confidence_comet
from .sentiment.session_analysis import aggregate_session_emotions, decide_empathy
import numpy as np
def augment_prompt(user_input, retrieved_docs, sentiment, score, empathy, query_type, reasoning):
	"""
	Constructs a prompt using retrieved documents, sentiment, query type, and user input,
	with structured reasoning and instructions for analysis.
	"""

	# Combine documents into context
	context = "\n".join(doc["text"] for doc in retrieved_docs)
	# Tone instructions based on sentiment
	if empathy:
		tone_map = {
			"sadness": "Speak gently, acknowledge the user's feelings, and offer emotional support. help them feel understood.",
			"fear": "Be calming and reassuring. Help reduce anxiety and offer clear next steps.",
			"anger": "Remain calm and respectful. Show understanding and offer constructive help. Avoid escalating the situation.",
		}
		tone_instruction = tone_map.get(sentiment.upper(), "Use a professional tone.")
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

	Sentiment: {sentiment} ({score})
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

	Sentiment: {sentiment} ({score})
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
	if user_input:
		last_msg = user_input[-1]
		last_probs, _ = predict_emotion_and_confidence_comet(last_msg)
		current_sentiment = id2label[np.argmax(last_probs)]
	else:
		current_sentiment = "neutral"  # default fallback

	print(f"Dominant Emotion: {dominant_emotion} ({score:.3f})")
	print(f"Second Dominant Emotion: {second_dominant_emotion} ({second_dominant_score:.3f})")
	print(f"Empathy Triggered? {empathy}")
	print(f"Current Sentiment (most recent message): {current_sentiment}")

	print(f"Current Sentiment (most recent message): {current_sentiment}")
	return {"label": dominant_emotion, "score": score, "empathy": empathy,  "current_sentiment": current_sentiment }  # placeholder for actual sentiment analysis logic