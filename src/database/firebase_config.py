import firebase_admin
from firebase_admin import credentials, auth

# Đường dẫn Service Account
cred = credentials.Certificate(
    r"D:\AI_PROJECT_SECRETS\serviceAccountKey.json"
)

# Khởi tạo Firebase Admin
firebase_app = firebase_admin.initialize_app(
    cred,
    {
        "projectId": "ai-tutor-63f7d"
    }
)