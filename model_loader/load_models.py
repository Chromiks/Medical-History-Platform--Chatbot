from llm.sentiment.emotion_model import load_emotion_model
from reasoning.lime_analysis import load_lime_model
from reasoning.response_generation import load_explainable_response_model


def load_all_models():
    emotion_tokenizer, emotion_classifier = load_emotion_model()
    lime_model, lime_tokenizer = load_lime_model()
    explainable_response_model, explainable_response_tokenizer = load_explainable_response_model()
    return emotion_tokenizer, emotion_classifier , lime_model, lime_tokenizer, explainable_response_model, explainable_response_tokenizer