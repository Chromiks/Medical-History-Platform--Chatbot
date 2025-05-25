#reasoning/response_generation.py
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from typing import List, Dict, Union
import torch

def load_explainable_response_model(model_name="Chromik/medical-chatbot-explainable-response-model"):
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, use_auth_token=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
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
    """
    Constructs the input dictionary for the chatbot model.

    Parameters:
    - sentiment: dict with 'label' (overall sentiment)
    - score: float, confidence for overall sentiment
    - empathy: bool, whether empathy is needed
    - current_sentiment: str, sentiment of the latest message
    - sentence: str, the user query
    - user_id: str, for retrieving internal documents
    - lime_emotion_sentence: str, explanation of emotional reasoning
    - technical: bool, whether to generate a technical explanation

    Returns:
    - dict ready to be passed to the chatbot model
    """

    # Determine tone instruction
    if empathy:
        tone_map = {
            "SADNESS": "Speak gently, acknowledge the user's feelings, and offer emotional support. help them feel understood.",
            "FEAR": "Be calming and reassuring. Help reduce anxiety and offer clear next steps.",
            "ANGER": "Remain calm and respectful. Show understanding and offer constructive help. Avoid escalating the situation.",
        }
        tone_instruction = tone_map.get(sentiment.upper(), "Use a professional tone.")
    else:
        tone_instruction = "Use a professional and informative tone and maintain a clear and supportive tone."

    # Format document text
    external_text = " ".join([doc["text"] for doc in external_docs])
    internal_text = " ".join([doc["text"] for doc in internal_docs])

    # Format sources from external documents
    sources = []
    for doc in external_docs:
        meta = doc.get("metadata", {})
        if meta:
            sources.append({
                "url": meta.get("url", "N/A"),
                "page": meta.get("page", "unknown")
            })

    # Compose input dictionary
    model_input = {
        "Current sentiment": current_sentiment,
        "Overall sentiment": {"label": sentiment, "score": score},
        "empathy needed": empathy,
        "tone instruction": tone_instruction,
        "Sentence": sentence,
        "external documents": external_text,
        "internal documents": internal_text,
        "Lime emotion sentence": lime_emotion_sentence,
        "Sources": sources,
        "Technical": technical
    }

    return model_input


def preprocess_chatbot_input(example: dict) -> str:
    """
    Converts the structured model input dictionary into a formatted prompt string
    suitable for the language model to process.
    """

    sources = example.get("Sources", [])
    formatted_sources = "\n".join(
        [f"- Page {src.get('page', '?')}: {src.get('url', 'N/A')}" for src in sources]
    ) if sources else "N/A"

    prompt = "\n".join([
        f"### Current sentiment: {example.get('Current sentiment', 'N/A')}",
        f"### Overall sentiment: {example.get('Overall sentiment', 'N/A')}",
        f"### Empathy needed: {example.get('empathy needed', False)}",
        f"### Query type: {example.get('query type', 'N/A')}",  # optional, might be missing
        f"### Sentence: {example.get('Sentence', '')}",
        f"### External context: {example.get('external documents', '')}",
        f"### Internal context: {example.get('internal documents', '')}",
        f"### Tone instruction: {example.get('tone instruction', '')}",
        f"### LIME emotion: {example.get('Lime emotion sentence', '')}",
        f"### LIME query: {example.get('Lime query type sentence', 'N/A')}",  # optional
        f"### Technical: {example.get('Technical', False)}",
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

    # Step 3: Tokenize and run model
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)

    with torch.no_grad():
        output_tokens = model.generate(**inputs)

    response = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
    print(response)
    return response
