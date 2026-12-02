import sys
from functools import lru_cache
from pathlib import Path

import joblib


# Khi chạy python src/app.py, Python cần thư mục gốc để tìm module ml.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ml.embedding import EMBEDDING_MODEL, embed_texts
from ml.writing_features import writing_features


MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "cefr_writing_v2.joblib"


@lru_cache(maxsize=1)
def load_writing_model():
    # Chỉ tải file mô hình do project tạo, rồi dùng lại cho các lượt nộp sau.
    try:
        saved = joblib.load(MODEL_PATH)
        model_name = saved["embedding_model"]
        classifier = saved["classifier"]
        embedding_size = saved["embedding_size"]
    except Exception as error:
        raise RuntimeError("Không tải được mô hình chấm bài viết.") from error

    if model_name != EMBEDDING_MODEL:
        raise RuntimeError("Model embedding khác model đã dùng khi huấn luyện.")
    return classifier, embedding_size


def predict_writing_level(answer_text: str) -> str:
    classifier, embedding_size = load_writing_model()
    vectors = embed_texts([answer_text])

    if not isinstance(vectors, list) or len(vectors) != 1:
        raise RuntimeError("Ollama phải trả về một vector cho một bài viết.")
    vector = vectors[0]
    if not isinstance(vector, list) or len(vector) != embedding_size:
        raise RuntimeError("Vector bài viết có số chiều không đúng.")

    try:
        features = writing_features(answer_text, vector)
        return str(classifier.predict([features])[0])
    except (ValueError, TypeError, IndexError) as error:
        raise RuntimeError("Không dự đoán được trình độ viết.") from error
