import re
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ml.embedding import EMBEDDING_MODEL, embed_texts

MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "cefr_sp_logistic.joblib"


def word_features(sentence):
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*", sentence)
    count = len(words)
    letters = sum(len(word.replace("'", "")) for word in words)
    return [count, letters / count if count else 0.0]


@lru_cache(maxsize=1)
def load_model():
    try:
        saved = joblib.load(MODEL_PATH)
        if saved["embedding_model"] != EMBEDDING_MODEL or saved["extra_features"] != ["word_count", "average_word_length"]:
            raise ValueError("Cấu hình đặc trưng không khớp với notebook.")
        return saved["classifier"], saved["scaler"]
    except Exception as error:
        raise RuntimeError("Không tải được mô hình CEFR-SP.") from error


def predict_text_difficulty(text):
    classifier, scaler = load_model()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if word_features(s)[0]]
    if not sentences:
        raise ValueError("Hãy nhập văn bản tiếng Anh.")
    vectors = embed_texts(sentences)
    try:
        # Ghép hai đặc trưng theo đúng thứ tự và thang đo của notebook.
        extra = scaler.transform([word_features(s) for s in sentences])
        features = np.column_stack((np.asarray(vectors, dtype=np.float32), extra))
        # Với đoạn nhiều câu, lấy mức có xác suất trung bình cao nhất.
        scores = classifier.predict_proba(features).mean(axis=0)
        return str(classifier.classes_[scores.argmax()])
    except (ValueError, TypeError) as error:
        raise RuntimeError("Không đánh giá được độ khó của văn bản.") from error
