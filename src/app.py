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
from firebase_admin.exceptions import FirebaseError
from datetime import timedelta
from pathlib import Path
import time


app = Flask(__name__)


# Thời hạn đăng nhập
SESSION_DURATION = timedelta(days=5)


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
            check_revoked=True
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
            check_revoked=True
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

    # Chưa có kết quả kiểm tra
    result = None

    response = make_response(
        render_template(
            "index.html",
            user=user,
            result=result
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


@app.get("/placement")
def placement():
    user = get_current_user()
    if not user:
        response = make_response(redirect(url_for("login")))
        response.delete_cookie("firebase_session")
        return response

    questions = load_placement_questions()
    response = make_response(render_template("placement.html", user=user, questions=questions))
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/chat")
def chat():
    user = get_current_user()
    if not user:
        response = make_response(redirect(url_for("login")))
        response.delete_cookie("firebase_session")
        return response

    response = make_response(render_template("chat.html", user=user))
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

@app.route("/api/chat", methods=["POST"])
def chat_api():
    if not same_origin():
        return jsonify(error="Invalid origin"), 403

    if not get_current_user():
        return jsonify(error="Vui lòng đăng nhập lại"), 401

    data = request.get_json(silent=True)
    message = data.get("message") if isinstance(data, dict) else None

    if not isinstance(message, str) or not message.strip():
        return jsonify(error="Vui lòng nhập tin nhắn"), 400

    try:
        reply = tutor_chat(message.strip())
    except APIError:
        app.logger.exception("Lỗi khi gọi Ollama")
        return jsonify(error="Không nhận được phản hồi từ Ollama"), 502

    if not reply.strip():
        return jsonify(error="Ollama trả về phản hồi rỗng"), 502

    return jsonify(reply=reply)

# ================= RUN APP =================


if __name__ == "__main__":
    app.run(debug=True)
