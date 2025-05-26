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
			"sadness": "Speak gently, acknowledge the user's feelings, and offer emotional support. Help them feel understood.",
			"fear": "Be calming and reassuring. Help reduce anxiety and offer clear next steps.",
			"anger": "Remain calm and respectful. Show understanding and offer constructive help. Avoid escalating the situation.",
		}
		tone_instruction = tone_map.get(sentiment.lower(), "Use a professional and clear tone while being supportive.")
	else:
		tone_instruction = "Use a professional and informative tone while maintaining clarity and supportiveness."

	# Reasoning prompt
	if reasoning:
		prompt = f"""
You are a knowledgeable and compassionate medical assistant. You are helping a patient who has described their symptoms or concerns.

Using the **context provided**, follow this structure when answering:

### Step-by-Step Response

1. **Reason through the user’s concern step by step**, using the medical context and patient history.
2. Focus on explaining how symptoms, history, and conditions are medically connected.
3. Keep your explanation accessible, but medically grounded. Use clear and respectful language.
4. If there are actionable next steps (tests, appointments, monitoring), list them in a section titled **"Suggested Actions"**.

### Important Guidelines
- **Avoid repeating the full patient record**; it will be shared separately if needed.
- **Do not restate** the user's question unless clarification is required.
- Use the tone provided below to guide your delivery.
---
**Medical Context:**
{context}

**Sentiment**: {sentiment} ({score})
**Tone**: {tone_instruction}
**Query Type**: {query_type}
---
**User Question**:{user_input}

### Response:
""".strip()

	else:
		prompt = f"""
You are a compassionate and knowledgeable medical assistant. A patient has shared their concern, and your role is to provide clear, supportive, and informative help based on the medical context.

Please follow these guidelines:

- Be concise and helpful, but also emotionally supportive when needed.
- Consider the patient's emotional state: they are feeling **{sentiment.lower()}** (confidence: {score}).
- Use the tone below to frame your message appropriately.
- If appropriate, offer comforting words or reassurance before diving into advice.
- It's okay to acknowledge uncertainty gently, but aim to be as informative as possible.
---
**Medical Context:**
{context}

**Tone**: {tone_instruction}
**Query Type**: {query_type}
**User Question**:{user_input}

### Response:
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