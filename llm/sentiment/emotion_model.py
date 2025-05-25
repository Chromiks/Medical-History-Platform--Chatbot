from transformers import AutoTokenizer, pipeline, AutoModelForSequenceClassification

def load_emotion_model(model_name="noursaber/distilbert-finetuned-emotions"):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
    emotion_classifier = pipeline("text-classification", model=model_name, return_all_scores=True)
    return tokenizer, emotion_classifier