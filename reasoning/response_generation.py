# reasoning/response_generation.py
# Load environment variables
import os
from typing import List, Dict, Union

import torch
from dotenv import load_dotenv
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

load_dotenv()

# Get Hugging Face token from environment variables
hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN")


def load_explainable_response_model(model_name="Chromik/medical-chatbot-explainable-response-model"):
	model = AutoModelForSeq2SeqLM.from_pretrained(model_name, use_auth_token=hf_token)
	tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=hf_token)
	return model, tokenizer


def build_model_input(
		sentiment: str,
		score: float,
		empathy: bool,
		current_sentiment: str,
		sentence: str,
		external_docs: List[Dict[str, Union[str, Dict[str, Union[str, int]]]]],
		internal_docs: List[Dict[str, Union[str, Dict[str, Union[str, int]]]]],
		lime_emotion_sentence: str,
		technical: bool
) -> dict:
    # Tone instruction logic
    tone_map = {
        "SADNESS": "Speak gently, acknowledge the user's feelings, and offer emotional support. help them feel understood",
        "FEAR": "Be calming and reassuring. Help reduce anxiety and offer clear next steps",
        "ANGER": "Remain calm and respectful. Show understanding and offer constructive help. Avoid escalating the situation",
    }

    tone_instruction = (
        tone_map.get(sentiment.upper())
        if empathy and sentiment.upper() in tone_map
        else "Use a professional and informative tone and maintain a clear and supportive tone."
    )

    # Format sources only (no text)
    sources = [
        {
            "url": doc.get("metadata", {}).get("url", "N/A"),
            "page": doc.get("metadata", {}).get("page", "unknown")
        }
        for doc in external_docs
    ]
    seen = set()
    unique_sources = []
    for s in sources:
        key = (s["url"], s["page"])
        if key not in seen:
            unique_sources.append(s)
            seen.add(key)
    internal_text = " ".join([doc.get("text", "") for doc in internal_docs])

    return {
        "Current sentiment": current_sentiment,
        "Overall sentiment": {"label": sentiment, "score": score},
        "empathy needed": empathy,
        "tone instruction": tone_instruction,
        "Sentence": sentence,
        "external documents": "",  # always blank in input
        "internal documents": internal_text,
        "Lime emotion sentence": lime_emotion_sentence,
        "Sources": unique_sources,
        "Technical": technical
    }


def preprocess_chatbot_input(example: dict) -> str:
    sources = example.get("Sources", [])
    formatted_sources = "\n".join(
        [f"- Page {src.get('page', '?')}: {src.get('url', 'N/A')}" for src in sources]
    ) if sources else "N/A"

    external_context_line = "To find out more about the medical context, press the button below labelled “Context Used.”"

    # 🆕 Strong early signal
    intro_line = (
        "Please generate a detailed and technical explanation of the situation."
        if example.get("Technical", False)
        else "Please respond in a casual and friendly tone to explain things simply."
    )

    prompt = "\n".join([
        intro_line,  # must be very first
        f"### Response style: {'Detailed and formal (technical explanation)' if example.get('Technical', False) else 'Conversational and friendly (non-technical explanation)'}",
        f"### Current sentiment: {example.get('Current sentiment', 'N/A')}",
        f"### Overall sentiment: {example.get('Overall sentiment', 'N/A')}",
        f"### Empathy needed: {example.get('empathy needed', False)}",
        f"### Sentence: {example.get('Sentence', '')}",
        f"### External context: {external_context_line}",
        f"### Internal context: {example.get('internal documents', '')}",
        f"### Tone instruction: {example.get('tone instruction', '')}",
        f"### LIME emotion: {example.get('Lime emotion sentence', '')}",
        f"### Sources:\n{formatted_sources}"
    ])

    return prompt

def generate_explainable_response(
		sentiment: str,
		score: float,
		empathy: bool,
		current_sentiment: str,
		sentence: str,
		external_docs: List[Dict[str, Union[str, Dict[str, Union[str, int]]]]],
		internal_docs: List[Dict[str, Union[str, Dict[str, Union[str, int]]]]],
		lime_emotion_sentence: str,
		technical: bool,
		model,
		tokenizer,
) -> str:
	"""
    Generates a model response using explainable input structure.

    Returns:
        str: The chatbot model's generated response.
    """

	# Step 1: Build the structured input dict
	model_input = build_model_input(
		sentiment=sentiment,
		score=score,
		empathy=empathy,
		current_sentiment=current_sentiment,
		sentence=sentence,
		external_docs=external_docs,
		internal_docs=internal_docs,
		lime_emotion_sentence=lime_emotion_sentence,
		technical=technical
	)

	# Step 2: Convert structured dict to prompt
	prompt = preprocess_chatbot_input(model_input)

	# 🔍 Show the actual input going to the model
	print("\n====== PROMPT TO MODEL ======\n")
	print(prompt)
	print("\n=============================\n")

	# Step 3: Tokenize and run model
	inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)

	with torch.no_grad():
		output_tokens = model.generate(
			**inputs,
			max_new_tokens=512,
			early_stopping=True,
			num_beams=4
		)

	response = tokenizer.decode(output_tokens[0], skip_special_tokens=True)

	print("\n====== MODEL RESPONSE ======\n")
	print(response)
	print("\n=============================\n")

	return response
