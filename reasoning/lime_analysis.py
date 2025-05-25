#reasoning/lime_analysis.py
from lime.lime_text import LimeTextExplainer
from transformers import T5ForConditionalGeneration, T5Tokenizer
import os
from dotenv import load_dotenv
# Load environment variables
load_dotenv()

# Get Hugging Face token from environment variables
hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN")

import numpy as np


#Create model agnostic reasoning explanation
def get_lime_explanation(sentence, classifier, class_names, num_features=6, num_samples=200):
    def predict_proba(texts):
        outputs = classifier(texts)
        return np.array([[o['score'] for o in out] for out in outputs])

    explainer = LimeTextExplainer(class_names=class_names)

    lime_exp = explainer.explain_instance(
        sentence,
        predict_proba,
        top_labels=len(class_names),
        num_features=num_features,
        num_samples=num_samples
    )

    return lime_exp


#Format reasoning Output
def format_lime_explanation(lime_exp, labelmap):
    pred_index = lime_exp.top_labels[0]
    pred_label = labelmap[pred_index]

    lines = [f"Predicted label: {pred_label}"]
    for label_idx, label in labelmap.items():
        contribs = lime_exp.as_list(label=label_idx)
        formatted = ", ".join([f"{word}:{score:.3f}" for word, score in contribs])
        lines.append(f"[{label}] {formatted}")

    return "\n".join(lines)

#Pass formatted reasoning to generate explanation
def generate_human_readable_explanation(formatted_input,model, tokenizer):
    model.eval()

    prompt = f"Explain the following input in a way that a user can easily understand: {formatted_input}"
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(model.device)

    outputs = model.generate(
        **inputs,
        max_length=128,
        num_beams=5,
        early_stopping=True,
        do_sample=False
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def load_lime_model(model_name = "Chromik/t5-no-hallucination-final"):
    model = T5ForConditionalGeneration.from_pretrained(model_name, use_auth_token=hf_token)
    tokenizer = T5Tokenizer.from_pretrained(model_name, use_auth_token=hf_token)
    return model, tokenizer


def explain_with_lime_and_llm(sentence, classifier, class_names, labelmap, model, tokenizer,
                              num_features=6, num_samples=200):
    # Step 1: Generate LIME explanation
    lime_exp = get_lime_explanation(sentence, classifier, class_names, num_features, num_samples)

    # Step 2: Format the LIME explanation into a readable string
    formatted = format_lime_explanation(lime_exp, labelmap)

    # Step 3: Generate human-readable explanation using LLM
    human_readable = generate_human_readable_explanation(formatted, model, tokenizer)

    return human_readable