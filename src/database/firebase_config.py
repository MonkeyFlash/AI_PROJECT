import os
from pathlib import Path

import firebase_admin
from firebase_admin import auth, credentials

FIREBASE_PROJECT_ID = "ai-tutor-63f7d"

# Mỗi máy trỏ biến môi trường đến file khóa riêng, nằm ngoài repo.
key_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
if not key_path:
    raise RuntimeError(
        "Thiếu GOOGLE_APPLICATION_CREDENTIALS. Hãy đặt biến này trong terminal chạy Flask."
    )

key_file = Path(key_path)
if not key_file.is_file():
    raise RuntimeError("GOOGLE_APPLICATION_CREDENTIALS không trỏ đến file khóa Firebase.")

credential = credentials.Certificate(str(key_file))
# Backend và Firebase JavaScript phải cùng project để xác thực ID token.
if credential.project_id != FIREBASE_PROJECT_ID:
    raise RuntimeError(f"File khóa Firebase phải thuộc project {FIREBASE_PROJECT_ID}.")

firebase_app = firebase_admin.initialize_app(
    credential,
    {"projectId": FIREBASE_PROJECT_ID},
)
