from pathlib import Path

import numpy as np
import onnxruntime as ort

LAB = Path(__file__).resolve().parents[1]
MODEL_PATH = LAB.parent / "lab08" / "results" / "baseline.onnx"
IMAGE_SHAPE = (28, 28)
CLASS_COUNT = 10


def preprocess(pixels):
    """Convert one already normalized grayscale image to float32 NCHW."""
    image = np.asarray(pixels, dtype=np.float64)
    if image.shape != IMAGE_SHAPE:
        raise ValueError("Expected 28 rows of 28 pixels.")
    if not np.isfinite(image).all() or np.any((image < 0) | (image > 1)):
        raise ValueError("Expected finite pixel values between 0 and 1.")
    return image.astype(np.float32)[None, None, :, :]


class FashionClassifier:
    def __init__(self, path=MODEL_PATH):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def probabilities(self, images):
        logits = self.session.run(["logits"], {"images": images})[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)
