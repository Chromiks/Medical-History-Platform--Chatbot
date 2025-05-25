import os

from dotenv import load_dotenv
from transformers import AutoTokenizer, pipeline

# Load environment variables from `.env`
load_dotenv()

# Get Hugging Face token from environment variables
hf_token = os.getenv("HUGGINGFACE_HUB_TOKEN")


def load_emotion_model(model_name="noursaber/distilbert-finetuned-emotions"):
	tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=hf_token)
	emotion_classifier = pipeline("text-classification", model=model_name, return_all_scores=True)
	return tokenizer, emotion_classifier
