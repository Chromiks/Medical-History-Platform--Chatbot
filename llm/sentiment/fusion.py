from .config import id2label, label2id
from  .comet_utils import comet_infer
from .emotion_model import load_emotion_model
from .comet_utils import load_comet_model

from .helpers import sliding_window_segments
from functools import cache
import numpy as np
comet_tokenizer, comet_model = load_comet_model()
@cache
def predict_emotion_and_confidence_comet(
        text: str,
        segmenting=False,
        window_size=6,
        stride=3,
        base_fusion_weight=0.6,  # base BERT importance
        relations=["xReact", "xWant", "oReact"],
        enable_bias_correction=True,
        comet_tokenizer= comet_tokenizer,
        comet_model= comet_model,
):
    tokenizer, emotion_classifier = load_emotion_model()
    if segmenting:
        segments = sliding_window_segments(text, window_size, stride)
    else:
        segments = [text]

    base_probs_list = []
    comet_probs_list = []
    comet_explanations = []

    for seg in segments:
        # Base emotion prediction
        raw_preds = emotion_classifier(seg)[0]
        probs = [0.0] * len(id2label)
        for pred in raw_preds:
            idx = int(pred["label"].split("_")[-1])
            probs[idx] = pred["score"]
        base_probs_list.append(probs)


        # Load once globally (or pass them into the function)

        # COMET reasoning
        comet_inferred_texts = []
        for rel in relations:
            prompt = f"why would {seg} happen?"
            comet_outputs = comet_infer(prompt, comet_tokenizer, comet_model, top_k=1)
            comet_inferred_texts.extend(comet_outputs)
        comet_explanations.append({rel: output for rel, output in zip(relations, comet_inferred_texts)})

        comet_probs_seg = []
        for output in comet_inferred_texts:
            if output.strip():
                comet_raw_preds = emotion_classifier(output)[0]
                comet_probs = [0.0] * len(id2label)
                for pred in comet_raw_preds:
                    idx = int(pred["label"].split("_")[-1])
                    comet_probs[idx] = pred["score"]
                comet_probs_seg.append(comet_probs)
        if comet_probs_seg:
            avg_comet_probs = np.mean(comet_probs_seg, axis=0)
            comet_probs_list.append(avg_comet_probs)
        else:
            comet_probs_list.append(np.zeros(len(id2label)))

    # 1. Average across segments
    avg_base_probs = np.mean(base_probs_list, axis=0)
    avg_comet_probs = np.mean(comet_probs_list, axis=0)

    # 2. Dynamic Fusion Weight (trust COMET more if sadness/fear are high)
    sad_idx = label2id["sadness"]
    fear_idx = label2id["fear"]
    anger_idx = label2id["anger"]

    distress_score = avg_comet_probs[sad_idx] + avg_comet_probs[fear_idx] + avg_comet_probs[anger_idx]

    fusion_weight = base_fusion_weight - 0.2 * distress_score
    fusion_weight = np.clip(fusion_weight, 0.4, 0.8)

    fused_probs = fusion_weight * avg_base_probs + (1 - fusion_weight) * avg_comet_probs

    # 3. Optional Bias Correction
    if enable_bias_correction:
        dominant_base = np.argmax(avg_base_probs)
        if id2label[dominant_base] in ["joy", "love"] and distress_score > 0.5:
            # Boost sadness or fear
            boost_idx = sad_idx if avg_comet_probs[sad_idx] > avg_comet_probs[fear_idx] else fear_idx
            fused_probs[boost_idx] += 0.15
            fused_probs /= fused_probs.sum()

    # 4. Final result
    sorted_indices = np.argsort(fused_probs)[::-1]
    dominant_idx = sorted_indices[0]
    second_idx = sorted_indices[1]

    first_confidence = fused_probs[dominant_idx]
    second_confidence = fused_probs[second_idx]
    first_predicted_emotion = id2label[dominant_idx]
    second_predicted_emotion = id2label[second_idx]

    # 🧠 Logging
    print(f"🗣️ Message: \"{text}\"")
    print(f"➡️ Dominant Emotion: {first_predicted_emotion} | Confidence: {first_confidence:.3f}")
    print(f"➡️ Second Dominant Emotion: {second_predicted_emotion} | Confidence: {second_confidence:.3f}")
    print(f"💬 COMET Inferences:")
    for seg_expl in comet_explanations:
        for rel, expl in seg_expl.items():
            print(f"    [{rel}] → {expl}")
    print(f"🧠 Dynamic Fusion Weight: {fusion_weight:.2f}")
    print(f"🛡️ Bias Correction Applied: {enable_bias_correction}")
    print("-" * 80)

    return np.array(fused_probs), first_confidence
