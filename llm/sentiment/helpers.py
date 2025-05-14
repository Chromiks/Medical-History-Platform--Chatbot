import numpy as np
def sliding_window_segments(text, window_size=6, stride=3):
    words = text.strip().split()
    segments = []
    for start in range(0, len(words) - window_size + 1, stride):
        segment = " ".join(words[start:start + window_size])
        segments.append(segment)
    if len(words) < window_size:
        segments.append(text)
    return segments
def get_time_decay_weights(length, decay_factor):
    if decay_factor == 0.0:
        return np.ones(length)
    steps = np.arange(length)
    return np.exp(decay_factor * (steps / length))
