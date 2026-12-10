from main import chat as tutor_chat
from openai import APIError

from flask import (
    Flask,
    render_template,
    redirect,
    url_for,
    request,
    jsonify,
    make_response
)

from database.firebase_config import auth
from firebase_admin import firestore
from google.api_core.exceptions import GoogleAPIError
from firebase_admin.exceptions import FirebaseError
from datetime import timedelta
from pathlib import Path
from tools import VALID_LEVELS, draw_quiz, submit_practice_quiz
from placement_model import predict_text_difficulty, word_features
import time


app = Flask(__name__)


# Thời hạn đăng nhập
SESSION_DURATION = timedelta(days=5)
CLOCK_SKEW_SECONDS = 5


# ================= KIỂM TRA NGUỒN YÊU CẦU =================

def same_origin():

    return request.headers.get("Origin") == request.host_url.rstrip("/")


# ================= KIỂM TRA USER =================

def get_current_user():

    session_cookie = request.cookies.get("firebase_session")

    if not session_cookie:
        return None

    try:

        user = auth.verify_session_cookie(
            session_cookie,
            check_revoked=True,
            clock_skew_seconds=CLOCK_SKEW_SECONDS,
        )

        return user

    except (FirebaseError, ValueError):

        return None


# ================= START =================

@app.route("/")
def start():

    user = get_current_user()

    if user:
        return redirect(url_for("home"))

    return redirect(url_for("login"))


# ================= LOGIN =================

@app.route("/login")
def login():

    user = get_current_user()

    if user:
        return redirect(url_for("home"))

    return render_template("login.html")


# ================= REGISTER =================

@app.route("/register")
def register():

    user = get_current_user()

    if user:
        return redirect(url_for("home"))

    return render_template("register.html")


# ================= TẠO SESSION =================

@app.route("/api/session/login", methods=["POST"])
def session_login():

    if not same_origin():
        return jsonify({"error": "Invalid origin"}), 403

    data = request.get_json(silent=True) or {}

    id_token = data.get("idToken")

    if not isinstance(id_token, str) or not id_token:

        return jsonify({
            "error": "Không tìm thấy Token"
        }), 400

    try:

        # Xác minh ID Token
        claims = auth.verify_id_token(
            id_token,
            check_revoked=True,
            clock_skew_seconds=CLOCK_SKEW_SECONDS,
        )

        # Chỉ chấp nhận đăng nhập gần đây
        if time.time() - claims["auth_time"] > 300:

            return jsonify({
                "error": "Vui lòng đăng nhập lại"
            }), 401

        # Tạo Session Cookie
        session_cookie = auth.create_session_cookie(
            id_token,
            expires_in=SESSION_DURATION
        )

        response = make_response(
            jsonify({"success": True})
        )

        response.set_cookie(
            "firebase_session",
            session_cookie,
            max_age=int(SESSION_DURATION.total_seconds()),
            httponly=True,
            secure=False,
            samesite="Lax"
        )

        return response

    except (FirebaseError, ValueError) as error:

        print("LOẠI LỖI:", type(error).__name__)
        print("CHI TIẾT LỖI:", str(error))

    return jsonify({
        "error": "Xác thực thất bại"
    }), 401

# ================= HOME =================

def placement_result_doc(user):
    # UID lấy từ phiên Firebase đã xác thực. Mỗi tài khoản có một kết quả mới nhất.
    return firestore.client().collection("users").document(user["uid"]).collection("placement").document("latest_text_difficulty")


@app.route("/home")
def home():

    user = get_current_user()

    # Chưa đăng nhập
    if not user:

        response = make_response(
            redirect(url_for("login"))
        )

        response.delete_cookie("firebase_session")

        return response

    result = None
    result_error = False
    try:
        result = placement_result_doc(user).get(retry=None, timeout=5).to_dict()
    except (GoogleAPIError, FirebaseError):
        app.logger.exception("Không đọc được kết quả đầu vào")
        result_error = True

    response = make_response(
        render_template(
            "index.html",
            user=user,
            result=result, result_error=result_error
        )
    )

    response.headers["Cache-Control"] = "no-store"

    return response


def load_placement_questions():
    path = Path(app.root_path) / "data" / "placement_questions.json"
    return app.json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/placement/submit")
def submit_placement():
    if not same_origin():
        return jsonify(error="Invalid origin"), 403

    if not get_current_user():
        return jsonify(error="Vui lòng đăng nhập lại."), 401

    questions = load_placement_questions()
    data = request.get_json(silent=True)
    answers = data.get("answers") if isinstance(data, dict) else None
    if not isinstance(answers, dict) or answers.keys() != {q["id"] for q in questions}:
        return jsonify(error="Vui lòng trả lời đủ các câu trong đề."), 400

    breakdown = {}
    for question in questions:
        choice = answers[question["id"]]
        if type(choice) is not int or not 0 <= choice < len(question["options"]):
            return jsonify(error="Có đáp án không hợp lệ."), 400

        topic = breakdown.setdefault(question["topic"], {"correct": 0, "total": 0})
        topic["total"] += 1
        topic["correct"] += int(choice == question["answer_index"])

    correct = sum(topic["correct"] for topic in breakdown.values())
    return jsonify(
        correct=correct,
        total=len(questions),
        score=round(10 * correct / len(questions), 2),
        breakdown=[{"name": name, **counts} for name, counts in breakdown.items()],
    )


@app.route("/placement", methods=["GET", "POST"])
def placement():
    user = get_current_user()
    if not user:
        response = make_response(redirect(url_for("login")))
        response.delete_cookie("firebase_session")
        return response

    path = Path(app.root_path) / "data" / "writing_prompts.json"
    prompts = app.json.loads(path.read_text(encoding="utf-8"))
    # Dùng cùng một đề cho mọi lượt kiểm tra đầu vào.
    prompt = next(item for item in prompts if item["id"] == "daily_routine_v1")
    answer_text = ""
    error = None
    reviewed = False
    predicted_level = None
    status = 200

    if request.method == "POST":
        if not same_origin():
            return "Invalid origin", 403

        if request.form.get("prompt_id") != prompt["id"]:
            return "Invalid writing prompt", 400

        answer_text = request.form.get("answer_text", "").strip()
        if len(answer_text) > 2000 or word_features(answer_text)[0] < 20:
            error = "Vui lòng viết ít nhất 20 từ và tối đa 2.000 ký tự."
            status = 400
        else:
            # Chỉ gửi bài viết hợp lệ sang mô hình. Giữ lại bài nếu chấm gặp lỗi.
            try:
                predicted_level = predict_text_difficulty(answer_text)
            except RuntimeError:
                app.logger.exception("Không thể chấm bài kiểm tra đầu vào")
                error = "Chưa thể chấm bài lúc này. Bài viết vẫn ở bên dưới để bạn thử lại."
                status = 503
            else:
                reviewed = True
                try:
                    placement_result_doc(user).set({
                        "level": predicted_level,
                        "updated_at": firestore.SERVER_TIMESTAMP,
                    }, retry=None, timeout=5)
                except (GoogleAPIError, FirebaseError):
                    app.logger.exception("Không lưu được kết quả đầu vào")
                    reviewed = False
                    error = f"Độ khó văn bản dự đoán: {predicted_level}. Chưa lưu được kết quả. Bạn có thể nộp lại."
                    status = 503

    response = make_response(render_template(
        "placement.html", user=user, prompt=prompt,
        answer_text=answer_text, error=error, reviewed=reviewed,
        predicted_level=predicted_level,
    ), status)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/chat")
def chat():
    user = get_current_user()
    if not user:
        response = make_response(redirect(url_for("login")))
        response.delete_cookie("firebase_session")
        return response

    try:
        result = placement_result_doc(user).get(retry=None, timeout=5).to_dict()
    except (GoogleAPIError, FirebaseError):
        app.logger.exception("Không đọc được độ khó văn bản khi mở chatbot")
        result = None

    response = make_response(render_template("chat.html", user=user, result=result))
    response.headers["Cache-Control"] = "no-store"
    return response


# ================= LOGOUT =================

@app.route("/logout", methods=["POST"])
def logout():

    if not same_origin():
        return "Invalid origin", 403

    response = make_response(
        redirect(url_for("login"))
    )

    response.delete_cookie("firebase_session")

    return response

@app.post("/api/chat/exercise")
def assign_exercise():
    if not same_origin():
        return jsonify(error="Invalid origin"), 403
    user = get_current_user()
    if not user:
        return jsonify(error="Bạn cần đăng nhập."), 401
    try:
        result = placement_result_doc(user).get(retry=None, timeout=5).to_dict() or {}
    except (GoogleAPIError, FirebaseError):
        app.logger.exception("Không đọc được mức luyện tập")
        return jsonify(error="Chưa tải được mức luyện tập. Bạn hãy thử lại."), 503

    level = result.get("level")
    if level not in VALID_LEVELS:
        return jsonify(reply="Bạn hãy làm bài kiểm tra đầu vào để mình chọn bài phù hợp.", needs_placement=True)
    try:
        questions = draw_quiz(level)
    except (OSError, ValueError, KeyError):
        return jsonify(error="Chưa tải được đề luyện tập."), 503
    return jsonify(reply=f"Bài tập {level} · Chọn một đáp án cho mỗi câu.", questions=questions)


@app.post("/api/chat/exercise/submit")
def submit_chat_exercise():
    if not same_origin():
        return jsonify(error="Invalid origin"), 403
    user = get_current_user()
    if not user:
        return jsonify(error="Bạn cần đăng nhập."), 401
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Bài nộp không hợp lệ."), 400
    result = submit_practice_quiz(data.get("ids"), data.get("choices"), user)
    return jsonify(result), (200 if result["ok"] else 503 if result.get("retry") else 400)


@app.route("/api/chat", methods=["POST"])
def chat_api():
    if not same_origin():
        return jsonify(error="Invalid origin"), 403

    user = get_current_user()
    if not user:
        return jsonify(error="Vui lòng đăng nhập lại"), 401

    data = request.get_json(silent=True)
    message = data.get("message") if isinstance(data, dict) else None

    if not isinstance(message, str) or not message.strip():
        return jsonify(error="Vui lòng nhập tin nhắn"), 400

    history = data.get("history", [])
    if not isinstance(history, list) or len(history) > 12:
        return jsonify(error="Lịch sử hội thoại không hợp lệ."), 400
    turns = []
    for turn in history:
        if not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant"):
            return jsonify(error="Lượt chat không hợp lệ."), 400
        content = turn.get("content")
        if not isinstance(content, str):
            return jsonify(error="Nội dung lịch sử không hợp lệ."), 400
        turns.append({"role": turn["role"], "content": content[:6000]})

    try:
        reply = tutor_chat(message.strip(), user=user, history=turns, quiz_selections=data.get("quiz"))
    except APIError:
        app.logger.exception("Lỗi khi gọi Ollama")
        return jsonify(error="Không nhận được phản hồi từ Ollama"), 502

    if isinstance(reply, dict) and reply.get("video"):
        return jsonify(reply=reply["reply"], video=reply["video"])

    if not reply.strip():
        return jsonify(error="Ollama trả về phản hồi rỗng"), 502

    return jsonify(reply=reply)

# ================= RUN APP =================


if __name__ == "__main__":
    app.run(debug=True)

