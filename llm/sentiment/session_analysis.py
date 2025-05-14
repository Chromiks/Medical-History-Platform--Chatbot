import numpy as np
from .fusion import predict_emotion_and_confidence_comet
from .helpers import get_time_decay_weights
from .config import id2label
def aggregate_session_emotions(session, time_decay_factor=0.0, confidence_scaling=0.0):
    message_probs = []
    confidences = []
    for msg in session:
        probs, conf = predict_emotion_and_confidence_comet(msg)
        message_probs.append(probs)
        confidences.append(conf)
    message_probs = np.array(message_probs)
    confidences = np.array(confidences)
    recency_weights = get_time_decay_weights(len(message_probs), time_decay_factor)
    if confidence_scaling == 0.0:
        adjusted_confidence = np.ones_like(confidences)
    else:
        adjusted_confidence = confidences ** confidence_scaling
    total_weights = recency_weights * adjusted_confidence
    weighted_probs = message_probs.T * total_weights
    session_probs = weighted_probs.sum(axis=1) / total_weights.sum()
    return session_probs

def decide_empathy(session_probs, empathy_threshold=0.0):
    # Get sorted indices in descending order of probability
    sorted_indices = np.argsort(session_probs)[::-1]
    # Get top 2
    dominant_idx = sorted_indices[0]
    second_dominant_idx = sorted_indices[1]
    dominant_emotion = id2label[dominant_idx]
    second_dominant_emotion = id2label[second_dominant_idx]
    dominant_score = session_probs[dominant_idx]
    second_dominant_score = session_probs[second_dominant_idx]
    if dominant_emotion in ["sadness", "anger", "fear"]:
        return dominant_emotion, dominant_score, dominant_score >= empathy_threshold, second_dominant_emotion, second_dominant_score
    return dominant_emotion, dominant_score, False, second_dominant_emotion, second_dominant_score
