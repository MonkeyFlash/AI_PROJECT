import json
from urllib.parse import urlencode
import hashlib
import random
import re
from pathlib import Path
from typing import Any

from firebase_admin import _apps as firebase_apps
from firebase_admin import firestore
from firebase_admin.exceptions import FirebaseError
from google.api_core.exceptions import GoogleAPIError

from placement_model import predict_text_difficulty, word_features

# Ngưỡng độ dài đoạn văn giống với màn hình kiểm tra đầu vào (/placement trong app.py)
MIN_WORDS = 20
MAX_CHARS = 2000

# Đường dẫn ngân hàng bài tập và danh sách trình độ hợp lệ
EXERCISES_PATH = Path(__file__).parent / "data" / "exercises.json"
VALID_LEVELS = ("A1", "A2", "B1", "B2")
OPTION_LABELS = ("A", "B", "C", "D")
MAX_HISTORY_LIMIT = 50

# Luật cứng xét tăng/giảm trình độ cho Tool 6 (tránh model nhỏ tự nhảy cấp tùy tiện)
MIN_ANSWERS_FOR_LEVEL_UPDATE = 5   # Cần tối thiểu 5 câu ở trình độ hiện tại
LEVEL_UP_ACCURACY = 80.0           # Đúng >= 80% (VD: 4/5 câu) -> tăng 1 bậc
LEVEL_DOWN_ACCURACY = 40.0         # Đúng <= 40% (VD: 2/5 câu) -> giảm 1 bậc


# ================= HỖ TRỢ KẾT NỐI FIRESTORE =================

def _get_firestore_client():
    """Trả về Firestore client dùng chung với Firebase đã khởi tạo của ứng dụng."""
    # Nếu chạy qua Flask (app.py), Firebase đã được khởi tạo sẵn.
    # Nếu chạy riêng lẻ (VD: terminal), thử import firebase_config để khởi tạo.
    if not firebase_apps:
        import database.firebase_config  # noqa: F401

    return firestore.client()


def _user_level_doc(uid: str):
    """Trả về đường dẫn document lưu trình độ mới nhất (đồng bộ với app.py)."""
    return (
        _get_firestore_client()
        .collection("users")
        .document(uid)
        .collection("placement")
        .document("latest_text_difficulty")
    )


def _learning_history_collection(uid: str):
    """Trả về collection lưu lịch sử làm bài của từng người học trên Firestore."""
    return (
        _get_firestore_client()
        .collection("users")
        .document(uid)
        .collection("learning_history")
    )


def _fetch_learning_history(
    uid: str,
    limit: int = 10,
    level: str | None = None,
    since: Any = None,
) -> list[dict[str, Any]]:
    """Đọc danh sách lịch sử làm bài mới nhất từ Firestore (dùng chung cho Tool 5 và Tool 6).

    Chỉ order_by trên 1 trường `answered_at` rồi lọc `level` (và mốc thời gian `since`)
    ở Python để không cần tạo composite index thủ công trên Firebase Console.
    """
    fetch_limit = max(limit * 4, MAX_HISTORY_LIMIT) if (level or since is not None) else limit
    query = (
        _learning_history_collection(uid)
        .order_by("answered_at", direction=firestore.Query.DESCENDING)
        .limit(fetch_limit)
    )
    snapshots = query.get(retry=None, timeout=5)

    since_ts = since.timestamp() if hasattr(since, "timestamp") else None
    records: list[dict[str, Any]] = []
    for snap in snapshots:
        data = snap.to_dict() if hasattr(snap, "to_dict") else None
        if not isinstance(data, dict):
            continue

        item_level = str(data.get("level") or "").strip().upper()
        if level and item_level != level:
            continue

        answered_at = data.get("answered_at")
        if since_ts is not None and hasattr(answered_at, "timestamp"):
            if answered_at.timestamp() <= since_ts:
                continue

        answered_at_str = answered_at.isoformat() if hasattr(answered_at, "isoformat") else None

        user_label = data.get("user_label")
        user_ans = data.get("user_answer")
        correct_label = data.get("correct_label")
        correct_ans = data.get("correct_answer")

        records.append(
            {
                "exercise_id": data.get("exercise_id"),
                "level": item_level,
                "question": data.get("question"),
                "user_answer": f"{user_label}. {user_ans}" if user_label else user_ans,
                "correct_answer": f"{correct_label}. {correct_ans}" if correct_label else correct_ans,
                "is_correct": bool(data.get("is_correct")),
                "answered_at": answered_at_str,
            }
        )
        if len(records) >= limit:
            break

    return records


# ================= HỖ TRỢ NGÂN HÀNG BÀI TẬP =================

def _load_exercise_bank() -> dict[str, list[dict[str, Any]]]:
    """Đọc file exercises.json và gắn mã exercise_id cố định (VD: A2_1) cho từng câu."""
    raw_data = json.loads(EXERCISES_PATH.read_text(encoding="utf-8"))
    bank: dict[str, list[dict[str, Any]]] = {}

    for level, items in raw_data.items():
        level_key = str(level).strip().upper()
        bank[level_key] = []
        for idx, item in enumerate(items, start=1):
            exercise_id = item.get("id") or f"{level_key}_{idx}"
            bank[level_key].append(
                {
                    "exercise_id": exercise_id,
                    "level": level_key,
                    "question": item["question"],
                    "options": item["options"],
                    "answer_index": item["answer_index"],
                }
            )

    return bank


def recent_quiz_items(history: list[dict[str, str]]) -> list[dict[str, Any]]:
    bank = _load_exercise_bank()
    by_id = {item["exercise_id"]: item for pool in bank.values() for item in pool}
    for turn in reversed(history):
        if turn["role"] != "assistant":
            continue
        content = turn["content"]
        ids = re.findall(r"^(?:\d+[.)]\s+)?((?:A1|A2|B1|B2)_\d+)\.\s+", content, re.M)
        if ids and all(key in by_id for key in ids):
            return [by_id[key] for key in ids]
        # Đề từ nút giao bài ở tab cũ chỉ có số thứ tự. So cả câu và các lựa chọn.
        if content.startswith("Bài tập "):
            pool = bank.get(content.split()[2], [])
            found = []
            for block in re.split(r"^\d+\. ", content, flags=re.M)[1:]:
                for item in pool:
                    lines = [item["question"]] + [
                        f"{_option_label(i)}. {opt}" for i, opt in enumerate(item["options"])
                    ]
                    if block.strip() == "\n".join(lines):
                        found.append(item)
                        break
            if found:
                return found
    return []


def review_current_quiz(selections):
    """Đối chiếu lựa chọn với đề gốc. Xem lại nhiều lần chỉ đọc kết quả."""
    if not isinstance(selections, list) or not 1 <= len(selections) <= QUIZ_SIZE:
        return "Chưa đọc được đề đang mở."
    lines = []
    answered = correct = 0
    for i, row in enumerate(selections, 1):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            return "Mã câu hỏi không hợp lệ."
        choice = row.get("choice")
        if choice is None:
            lines.append(f"Câu {i}: chưa chọn.")
            continue
        if not isinstance(choice, str) or choice not in OPTION_LABELS:
            return f"Lựa chọn ở câu {i} không hợp lệ."
        result = check_answer(row["id"], choice)
        if not result["ok"]:
            return result["error"]
        answered += 1
        correct += int(result["is_correct"])
        verdict = "Đúng." if result["is_correct"] else f"Sai. Đáp án đúng: {result['correct_answer']}."
        lines.append(f"Câu {i}: {result['question']} — Bạn chọn {result['user_answer']}. {verdict}")
    if not answered:
        return "Bạn chưa chọn đáp án nào. Hãy chọn đáp án ngay trên đề vừa giao rồi nhắn xem lại bài."
    return "\n".join([f"Bạn đã làm {answered}/{len(selections)} câu, đúng {correct}/{answered} câu đã làm.", *lines])


def recent_quiz_answers(history: list[dict[str, str]]) -> str | None:
    items = recent_quiz_items(history)
    if not items:
        return None
    lines = ["Đáp án bài vừa giao:"]
    for number, item in enumerate(items, 1):
        index = item["answer_index"]
        lines.append(f"{number}. {_option_label(index)}. {item['options'][index]}")
    return "\n".join(lines)


def invalid_quiz_positions(items, choices):
    return [i for i, (item, choice) in enumerate(zip(items, choices))
            if choice not in OPTION_LABELS[:len(item["options"])]]


def merge_quiz_correction(items, choices, previous_reply):
    # Dùng lại các lựa chọn đã nhận nếu học sinh chỉ sửa những câu được hỏi.
    if not previous_reply.startswith("Lựa chọn đã nhận: "):
        return choices
    original = previous_reply.splitlines()[0].removeprefix("Lựa chọn đã nhận: ").split()
    if len(original) != len(items):
        return choices
    pending = invalid_quiz_positions(items, original)
    if len(choices) == len(pending):
        for pos, value in zip(pending, choices):
            original[pos] = value
        return original
    return choices


def grade_quiz_choices(items, choices, user):
    if len(choices) != len(items):
        return (f"Bài vừa giao có {len(items)} câu, bạn đã gửi {len(choices)} lựa chọn. "
                f"Hãy gửi đủ {len(items)} đáp án theo thứ tự trong một tin nhắn.")
    pending = invalid_quiz_positions(items, choices)
    if pending:
        lines = ["Lựa chọn đã nhận: " + " ".join(choices)]
        for pos in pending:
            valid = "/".join(OPTION_LABELS[:len(items[pos]["options"])])
            lines.append(f"Câu {pos + 1}: bạn chọn {choices[pos]}, câu này chỉ có {valid}.")
        lines.append("Bạn chỉ cần gửi lại lựa chọn cho câu cần sửa theo thứ tự trên.")
        return "\n".join(lines)
    if user and len(items) == QUIZ_SIZE:
        result = submit_practice_quiz([item["exercise_id"] for item in items], choices, user)
        return result.get("reply") or result["error"]
    lines = []
    score = 0
    saved = True
    for number, (item, choice) in enumerate(zip(items, choices), 1):
        result = check_answer(item["exercise_id"], choice, user=user)
        if not result["ok"]:
            lines.append(f"Câu {number}: {result['error']}")
            continue
        score += int(result["is_correct"])
        verdict = "đúng" if result["is_correct"] else f"sai, đáp án đúng là {result['correct_answer']}"
        lines.append(f"Câu {number}: {choice} — {verdict}.")
        saved = saved and result["history_saved"]
    lines.append(f"Kết quả: {score}/{len(items)} câu đúng.")
    if user and not saved:
        lines.append("Một số kết quả chưa được lưu vào lịch sử.")
    return "\n".join(lines)


def practice_level_after_quiz(level, score):
    percent = score * 100 / QUIZ_SIZE
    index = VALID_LEVELS.index(level)
    if percent >= LEVEL_UP_ACCURACY:
        index = min(index + 1, len(VALID_LEVELS) - 1)
    elif percent <= LEVEL_DOWN_ACCURACY:
        index = max(index - 1, 0)
    return VALID_LEVELS[index]


def submit_practice_quiz(ids, choices, user=None):
    """Chấm trọn đề bằng đáp án gốc và ghi lịch sử, mức mới trong một giao dịch."""
    if not user or not user.get("uid"):
        return {"ok": False, "error": "Bạn cần đăng nhập để nộp bài."}
    if (not isinstance(ids, list) or len(ids) != QUIZ_SIZE or not all(isinstance(x, str) for x in ids)
            or len(set(ids)) != QUIZ_SIZE or not isinstance(choices, list) or len(choices) != QUIZ_SIZE):
        return {"ok": False, "error": "Hãy nộp đủ 10 câu của cùng một đề."}
    bank = {q["exercise_id"]: q for pool in _load_exercise_bank().values() for q in pool}
    items = [bank[key] for key in ids if key in bank]
    if len(items) != QUIZ_SIZE or len({q["level"] for q in items}) != 1 or invalid_quiz_positions(items, choices):
        return {"ok": False, "error": "Mã câu, mức hoặc đáp án đã chọn không hợp lệ."}

    uid = user["uid"]
    quiz_level = items[0]["level"]
    key = hashlib.sha256("|".join(ids).encode()).hexdigest()
    level_doc = _user_level_doc(uid)
    receipt = level_doc.parent.parent.collection("practice_quizzes").document(key)
    history = _learning_history_collection(uid)

    @firestore.transactional
    def save(transaction):
        previous = receipt.get(transaction=transaction)
        if previous.exists:
            return previous.to_dict()["result"]
        profile = level_doc.get(transaction=transaction).to_dict() or {}
        current = profile.get("level")
        lines = []
        score = 0
        for number, (item, choice) in enumerate(zip(items, choices), 1):
            answer = item["answer_index"]
            correct_label = OPTION_LABELS[answer]
            correct_text = item["options"][answer]
            correct = choice == correct_label
            score += int(correct)
            verdict = "đúng" if correct else f"sai, đáp án đúng là {correct_label}. {correct_text}"
            lines.append(f"Câu {number}: {choice} — {verdict}.")
            transaction.set(history.document(f"{key}_{number}"), {
                "exercise_id": item["exercise_id"], "level": quiz_level, "question": item["question"],
                "user_label": choice, "user_answer": item["options"][OPTION_LABELS.index(choice)],
                "correct_label": correct_label, "correct_answer": correct_text,
                "is_correct": correct, "answered_at": firestore.SERVER_TIMESTAMP,
            })
        lines.append(f"Kết quả: {score}/{QUIZ_SIZE} câu đúng.")
        if current == quiz_level:
            new = practice_level_after_quiz(current, score)
            lines.append(f"Mức luyện tập: {current} → {new}." if current != new else f"Giữ mức luyện tập {current}.")
            transaction.set(level_doc, {"level": new, "previous_level": current,
                            "updated_reason": "practice_quiz", "updated_at": firestore.SERVER_TIMESTAMP}, merge=True)
        else:
            lines.append("Đã lưu bài luyện. Chỉ xét đổi mức khi làm đề ở mức hiện tại.")
        result = {"ok": True, "reply": "\n".join(lines)}
        transaction.set(receipt, {"result": result, "graded_at": firestore.SERVER_TIMESTAMP})
        return result
    try:
        return save(_get_firestore_client().transaction())
    except (GoogleAPIError, FirebaseError, RuntimeError, ValueError):
        return {"ok": False, "error": "Chưa lưu được bài. Bạn có thể gửi lại.", "retry": True}


def _find_exercise_by_id(exercise_id: str) -> dict[str, Any] | None:
    """Tìm đúng 1 câu hỏi trong exercises.json theo mã exercise_id (VD: A2_1)."""
    target_id = exercise_id.strip().upper()
    bank = _load_exercise_bank()
    for items in bank.values():
        for item in items:
            if item["exercise_id"].upper() == target_id:
                return item
    return None


def _option_label(index: int) -> str:
    """Chuyển chỉ số 0, 1, 2, 3 thành nhãn A, B, C, D."""
    return OPTION_LABELS[index] if 0 <= index < len(OPTION_LABELS) else str(index + 1)


def _resolve_answer_index(user_answer: Any, options: list[str]) -> int | None:
    """Chuẩn hóa câu trả lời của người học về chỉ số đáp án (0, 1, 2...).

    Hỗ trợ 3 kiểu nhập phổ biến:
      1. Nhãn chữ cái: "A", "b", "C.", "A. visited"
      2. Nội dung đáp án: "visited", "to buy"
      3. Chỉ số số (0-based): "0", "1", "2"
    """
    if user_answer is None or isinstance(user_answer, bool):
        return None

    # Trường hợp 1: LLM truyền trực tiếp số nguyên (0, 1, 2...)
    if isinstance(user_answer, int):
        return user_answer if 0 <= user_answer < len(options) else None

    if not isinstance(user_answer, str) or not user_answer.strip():
        return None

    cleaned = user_answer.strip()
    lowered = cleaned.lower()

    # Trường hợp 2: Nhãn chữ cái có dấu phân cách rõ ràng ("A.", "B)", "A. visited")
    prefixed_match = re.match(r"^([A-Da-d])[\.\)\:\s]+(.*)$", cleaned)
    if prefixed_match:
        idx = OPTION_LABELS.index(prefixed_match.group(1).upper())
        rest = prefixed_match.group(2).strip()
        if idx < len(options) and (not rest or rest.lower() == options[idx].strip().lower()):
            return idx

    # Trường hợp 3: Một chữ cái IN HOA duy nhất ("A", "B", "C", "D") -> luôn hiểu là nhãn lựa chọn
    # (tránh nhầm nhãn "A" với đáp án là mạo từ "a" trong câu kiểu A2_3)
    if cleaned in OPTION_LABELS:
        idx = OPTION_LABELS.index(cleaned)
        if idx < len(options):
            return idx

    # Trường hợp 4: Khớp chính xác nội dung đáp án ("visited", "a", "any", "to buy"...)
    for idx, opt in enumerate(options):
        if lowered == opt.strip().lower():
            return idx

    # Trường hợp 5: Một chữ cái thường ("a", "b", "c", "d") khi không trùng nội dung đáp án nào
    if cleaned.upper() in OPTION_LABELS:
        idx = OPTION_LABELS.index(cleaned.upper())
        if idx < len(options):
            return idx

    # Trường hợp 6: Chuỗi số nguyên ("0", "1", "2")
    if cleaned.isdigit():
        idx = int(cleaned)
        if 0 <= idx < len(options):
            return idx

    return None


# ================= TOOL 1: PREDICT_LEVEL =================

def predict_level(text: str) -> dict[str, Any]:
    """Dự đoán trình độ CEFR (A1-B2) từ đoạn văn tiếng Anh bằng mô hình ML."""
    # Bước 1: Kiểm tra đầu vào không rỗng và đúng kiểu chuỗi
    if not isinstance(text, str) or not text.strip():
        return {
            "ok": False,
            "error": "Văn bản đầu vào đang rỗng. Hãy nhập một đoạn tiếng Anh.",
        }

    # Bước 2: Làm sạch khoảng trắng và đếm số từ tiếng Anh bằng word_features()
    cleaned = text.strip()
    word_count = word_features(cleaned)[0]

    # Bước 3: Kiểm tra độ dài hợp lệ (tối thiểu 20 từ, tối đa 2.000 ký tự)
    if word_count < MIN_WORDS or len(cleaned) > MAX_CHARS:
        return {
            "ok": False,
            "error": (
                f"Đoạn văn cần tối thiểu {MIN_WORDS} từ tiếng Anh và tối đa {MAX_CHARS} ký tự "
                f"(hiện tại: {word_count} từ, {len(cleaned)} ký tự)."
            ),
            "word_count": word_count,
        }

    # Bước 4: Gọi mô hình ML (bge-m3 embedding + Logistic Regression CEFR-SP)
    # Bắt lỗi để trả về JSON an toàn cho LLM, tránh làm sập vòng lặp Agent
    try:
        level = predict_text_difficulty(cleaned)
    except ValueError as error:
        return {"ok": False, "error": str(error)}
    except RuntimeError as error:
        return {
            "ok": False,
            "error": f"Không thể chạy mô hình dự đoán trình độ lúc này: {error}",
        }

    # Bước 5: Trả kết quả chuẩn hóa để LLM đọc và phản hồi cho người học
    return {
        "ok": True,
        "level": level,
        "word_count": word_count,
    }


# ================= TOOL 2: GET_USER_LEVEL =================

def get_user_level(user: dict[str, Any] | None = None) -> dict[str, Any]:
    """Lấy trình độ CEFR hiện tại của người học đang đăng nhập từ Firestore."""
    # Bước 1: Lấy uid từ phiên đăng nhập do backend (Flask) truyền xuống.
    # Không cho LLM tự truyền uid để tránh đọc nhầm hoặc giả mạo tài khoản khác.
    uid = user.get("uid") if isinstance(user, dict) else None
    if not isinstance(uid, str) or not uid.strip():
        return {
            "ok": False,
            "error": "Chưa xác định được tài khoản người dùng (hãy đăng nhập trên web để lấy trình độ từ Firebase).",
        }

    # Bước 2: Đọc document trình độ mới nhất trên Firestore (timeout 5 giây giống app.py)
    try:
        snapshot = _user_level_doc(uid).get(retry=None, timeout=5)
        data = snapshot.to_dict() if snapshot.exists else {}
    except (GoogleAPIError, FirebaseError, RuntimeError) as error:
        return {
            "ok": False,
            "error": f"Không thể đọc trình độ từ Firebase lúc này: {error}",
        }

    # Bước 3: Kiểm tra xem người dùng đã từng có trình độ hay chưa
    level = data.get("level") if isinstance(data, dict) else None
    if not isinstance(level, str) or not level.strip():
        return {
            "ok": True,
            "has_level": False,
            "level": None,
            "message": (
                "Người học chưa có trình độ được lưu trên hệ thống. "
                "Hãy gợi ý người học làm bài kiểm tra đầu vào hoặc gửi một đoạn tiếng Anh (tối thiểu 20 từ) để đánh giá."
            ),
        }

    # Bước 4: Chuyển timestamp (nếu có) sang chuỗi ISO để json.dumps không bị lỗi kiểu datetime
    updated_at = data.get("updated_at")
    updated_at_str = updated_at.isoformat() if hasattr(updated_at, "isoformat") else None

    # Bước 5: Trả trình độ hiện tại về cho vòng lặp Agent
    return {
        "ok": True,
        "has_level": True,
        "level": level.strip(),
        "updated_at": updated_at_str,
    }


# ================= TOOL 3: GENERATE_EXERCISE =================

QUIZ_SIZE = 10


def draw_quiz(level):
    pool = _load_exercise_bank().get(level, [])
    if len(pool) < QUIZ_SIZE:
        raise ValueError(f"Ngân hàng chưa đủ {QUIZ_SIZE} câu cho mức {level}.")
    return random.sample(pool, QUIZ_SIZE)


def generate_exercise(level: str) -> dict[str, Any]:
    """Lấy bài tập ngữ pháp trắc nghiệm theo trình độ CEFR (A1-B2) từ exercises.json."""
    # Bước 1: Chuẩn hóa và kiểm tra trình độ đầu vào (chỉ nhận A1, A2, B1, B2)
    if not isinstance(level, str) or not level.strip():
        return {
            "ok": False,
            "error": f"Thiếu trình độ bài tập. Hãy truyền một trong các mức: {', '.join(VALID_LEVELS)}.",
        }

    normalized_level = level.strip().upper()
    if normalized_level not in VALID_LEVELS:
        return {
            "ok": False,
            "error": (
                f"Trình độ '{level}' không hợp lệ. "
                f"Hệ thống hiện chỉ hỗ trợ: {', '.join(VALID_LEVELS)}."
            ),
        }

    try:
        selected = draw_quiz(normalized_level)
    except (OSError, ValueError, KeyError) as error:
        return {"ok": False, "error": str(error)}

    # Bước 5: Đóng gói đề bài gửi cho LLM (QUAN TRỌNG: ẩn answer_index để tránh lộ đáp án!)
    exercises = []
    for item in selected:
        labeled_options = [
            {"label": _option_label(idx), "text": opt}
            for idx, opt in enumerate(item["options"])
        ]
        exercises.append(
            {
                "exercise_id": item["exercise_id"],
                "question": item["question"],
                "options": labeled_options,
            }
        )

    return {
        "ok": True,
        "level": normalized_level,
        "count": len(exercises),
        "exercises": exercises,
    }


# ================= TOOL 4: CHECK_ANSWER =================

def check_answer(
    exercise_id: str,
    user_answer: str,
    user: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Chấm đáp án một câu bài tập theo mã exercise_id và lưu kết quả vào lịch sử học."""
    # Bước 1: Kiểm tra mã bài tập đầu vào
    if not isinstance(exercise_id, str) or not exercise_id.strip():
        return {
            "ok": False,
            "error": "Thiếu mã bài tập (exercise_id), ví dụ: A2_1.",
        }

    # Bước 2: Tra câu hỏi gốc (có kèm answer_index ẩn ở server) từ exercises.json
    try:
        exercise = _find_exercise_by_id(exercise_id)
    except (OSError, ValueError, KeyError) as error:
        return {
            "ok": False,
            "error": f"Không thể đọc ngân hàng bài tập để chấm: {error}",
        }

    if exercise is None:
        return {
            "ok": False,
            "error": f"Không tìm thấy bài tập có mã '{exercise_id}'. Hãy kiểm tra lại mã (VD: A1_1, A2_1, B1_1, B2_1).",
        }

    # Bước 3: Chuyển câu trả lời của người học ("A", "visited", "0"...) về chỉ số đáp án
    options = exercise["options"]
    selected_index = _resolve_answer_index(user_answer, options)
    if selected_index is None:
        valid_choices = ", ".join(f"{_option_label(i)} ({opt})" for i, opt in enumerate(options))
        return {
            "ok": False,
            "error": f"Đáp án '{user_answer}' không khớp lựa chọn nào. Các lựa chọn hợp lệ: {valid_choices}.",
        }

    # Bước 4: Đối chiếu với đáp án đúng ở server
    correct_index = exercise["answer_index"]
    is_correct = selected_index == correct_index

    selected_label = _option_label(selected_index)
    selected_text = options[selected_index]
    correct_label = _option_label(correct_index)
    correct_text = options[correct_index]

    # Bước 5: Lưu kết quả vào Firestore (users/{uid}/learning_history) nếu người dùng đã đăng nhập
    # Nếu lưu gặp lỗi hoặc chưa đăng nhập, vẫn trả kết quả chấm bài bình thường (không làm mất điểm chấm)
    history_saved = False
    history_note: str | None = None
    uid = user.get("uid") if isinstance(user, dict) else None

    if isinstance(uid, str) and uid.strip():
        record = {
            "exercise_id": exercise["exercise_id"],
            "level": exercise["level"],
            "question": exercise["question"],
            "user_label": selected_label,
            "user_answer": selected_text,
            "correct_label": correct_label,
            "correct_answer": correct_text,
            "is_correct": is_correct,
            "answered_at": firestore.SERVER_TIMESTAMP,
        }
        try:
            _learning_history_collection(uid).add(record, retry=None, timeout=5)
            history_saved = True
        except (GoogleAPIError, FirebaseError, RuntimeError) as error:
            history_note = f"Đã chấm bài nhưng chưa lưu được vào lịch sử Firebase: {error}"
    else:
        history_note = "Chưa đăng nhập nên kết quả chưa được lưu vào lịch sử Firebase."

    # Bước 6: Trả kết quả chấm chi tiết để LLM giải thích nguyên nhân đúng/sai cho người học
    result: dict[str, Any] = {
        "ok": True,
        "exercise_id": exercise["exercise_id"],
        "level": exercise["level"],
        "question": exercise["question"],
        "user_answer": f"{selected_label}. {selected_text}",
        "correct_answer": f"{correct_label}. {correct_text}",
        "is_correct": is_correct,
        "history_saved": history_saved,
    }
    if history_note:
        result["history_note"] = history_note
    return result


# ================= TOOL 5: GET_LEARNING_HISTORY =================

def get_learning_history(
    limit: int = 10,
    level: str | None = None,
    user: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lấy lịch sử làm bài gần nhất và thống kê tỷ lệ đúng/sai của người học từ Firestore."""
    # Bước 1: Lấy uid từ phiên đăng nhập do backend truyền xuống (không để LLM tự truyền)
    uid = user.get("uid") if isinstance(user, dict) else None
    if not isinstance(uid, str) or not uid.strip():
        return {
            "ok": False,
            "error": "Chưa xác định được tài khoản người dùng (hãy đăng nhập trên web để xem lịch sử làm bài).",
        }

    # Bước 2: Kiểm tra và chuẩn hóa tham số `limit` (mặc định 10, giới hạn 1..50)
    if isinstance(limit, bool):
        return {"ok": False, "error": "Tham số limit phải là số nguyên dương."}
    try:
        requested_limit = int(limit)
    except (TypeError, ValueError):
        return {"ok": False, "error": "Tham số limit phải là số nguyên dương."}

    if requested_limit < 1:
        return {"ok": False, "error": "Tham số limit phải lớn hơn hoặc bằng 1."}
    requested_limit = min(requested_limit, MAX_HISTORY_LIMIT)

    # Bước 3: Kiểm tra bộ lọc `level` (tùy chọn: nếu có thì phải thuộc A1..B2)
    normalized_level: str | None = None
    if level is not None and str(level).strip():
        normalized_level = str(level).strip().upper()
        if normalized_level not in VALID_LEVELS:
            return {
                "ok": False,
                "error": (
                    f"Trình độ lọc '{level}' không hợp lệ. "
                    f"Chỉ hỗ trợ: {', '.join(VALID_LEVELS)}."
                ),
            }

    # Bước 4: Đọc lịch sử từ Firestore (users/{uid}/learning_history)
    try:
        records = _fetch_learning_history(uid, limit=requested_limit, level=normalized_level)
    except (GoogleAPIError, FirebaseError, RuntimeError) as error:
        return {
            "ok": False,
            "error": f"Không thể đọc lịch sử làm bài từ Firebase lúc này: {error}",
        }

    # Bước 5: Xử lý trường hợp người học chưa có bản ghi nào
    if not records:
        scope_note = f" ở trình độ {normalized_level}" if normalized_level else ""
        return {
            "ok": True,
            "total": 0,
            "correct": 0,
            "incorrect": 0,
            "accuracy": 0.0,
            "by_level": {},
            "records": [],
            "message": f"Người học chưa có lịch sử làm bài nào{scope_note}.",
        }

    # Bước 6: Tính sẵn thống kê tổng quan và theo từng level ở Python (tránh model nhỏ tự tính nhầm)
    total = len(records)
    correct = sum(1 for item in records if item["is_correct"])
    incorrect = total - correct
    accuracy = round(100.0 * correct / total, 1)

    by_level: dict[str, dict[str, Any]] = {}
    for item in records:
        lvl = item["level"] or "UNKNOWN"
        stats = by_level.setdefault(lvl, {"correct": 0, "total": 0})
        stats["total"] += 1
        if item["is_correct"]:
            stats["correct"] += 1
    for stats in by_level.values():
        stats["accuracy"] = round(100.0 * stats["correct"] / stats["total"], 1)

    # Bước 7: Trả lịch sử và thống kê về cho LLM nhận xét tiến độ học tập
    return {
        "ok": True,
        "filter_level": normalized_level,
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": accuracy,
        "by_level": by_level,
        "records": records,
    }


# ================= TOOL 6: UPDATE_USER_LEVEL =================

def update_user_level(
    initial_level: str | None = None,
    user: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Đánh giá kết quả làm bài gần nhất và cập nhật trình độ CEFR trên Firestore theo luật cứng.

    - Nếu người học CHƯA có trình độ trên Firestore và có `initial_level` (từ predict_level):
      lưu làm trình độ khởi đầu.
    - Nếu người học ĐÃ có trình độ trên Firestore: bỏ qua `initial_level`, tự kiểm tra
      tối thiểu 5 câu gần nhất ở trình độ hiện tại (tính từ sau lần cập nhật gần nhất):
        * accuracy >= 80% -> tăng 1 bậc (A1 -> A2 -> B1 -> B2)
        * accuracy <= 40% -> giảm 1 bậc (B2 -> B1 -> A2 -> A1)
        * ở giữa          -> giữ nguyên trình độ hiện tại
    """
    # Bước 1: Lấy uid từ phiên đăng nhập do backend truyền xuống (không để LLM tự truyền)
    uid = user.get("uid") if isinstance(user, dict) else None
    if not isinstance(uid, str) or not uid.strip():
        return {
            "ok": False,
            "error": "Chưa xác định được tài khoản người dùng (hãy đăng nhập trên web để cập nhật trình độ).",
        }

    # Bước 2: Đọc trình độ hiện tại của người học từ Firestore
    try:
        snapshot = _user_level_doc(uid).get(retry=None, timeout=5)
        current_data = snapshot.to_dict() if snapshot.exists else {}
    except (GoogleAPIError, FirebaseError, RuntimeError) as error:
        return {
            "ok": False,
            "error": f"Không thể đọc trình độ hiện tại từ Firebase: {error}",
        }

    current_level_raw = current_data.get("level") if isinstance(current_data, dict) else None
    current_level = (
        current_level_raw.strip().upper()
        if isinstance(current_level_raw, str) and current_level_raw.strip()
        else None
    )

    # Bước 3: Nhánh người học MỚI chưa có trình độ trên Firestore
    if current_level not in VALID_LEVELS:
        if initial_level is not None and str(initial_level).strip():
            normalized_init = str(initial_level).strip().upper()
            if normalized_init not in VALID_LEVELS:
                return {
                    "ok": False,
                    "error": (
                        f"Trình độ khởi đầu '{initial_level}' không hợp lệ. "
                        f"Chỉ hỗ trợ: {', '.join(VALID_LEVELS)}."
                    ),
                }
            try:
                _user_level_doc(uid).set(
                    {
                        "level": normalized_init,
                        "updated_at": firestore.SERVER_TIMESTAMP,
                        "updated_reason": "initial_placement",
                    },
                    merge=True,
                    retry=None,
                    timeout=5,
                )
            except (GoogleAPIError, FirebaseError, RuntimeError) as error:
                return {
                    "ok": False,
                    "error": f"Không thể lưu trình độ khởi đầu lên Firebase: {error}",
                }

            return {
                "ok": True,
                "updated": True,
                "previous_level": None,
                "new_level": normalized_init,
                "reason": "initial_placement",
                "message": f"Đã lưu trình độ khởi đầu {normalized_init} cho tài khoản của bạn.",
            }

        return {
            "ok": False,
            "error": (
                "Người học chưa có trình độ trên hệ thống. "
                "Hãy làm bài kiểm tra đầu vào hoặc gửi đoạn tiếng Anh (>= 20 từ) để predict_level đánh giá trước."
            ),
        }

    # Bước 4: Đọc tối đa 5 bài làm gần nhất ở trình độ hiện tại (sau lần cập nhật level gần nhất)
    last_updated_at = current_data.get("updated_at") if isinstance(current_data, dict) else None
    try:
        recent = _fetch_learning_history(
            uid,
            limit=MIN_ANSWERS_FOR_LEVEL_UPDATE,
            level=current_level,
            since=last_updated_at,
        )
    except (GoogleAPIError, FirebaseError, RuntimeError) as error:
        return {
            "ok": False,
            "error": f"Không thể đọc lịch sử làm bài từ Firebase để xét cập nhật trình độ: {error}",
        }

    # Bước 5: Kiểm tra đủ số câu tối thiểu hay chưa (tránh nâng/hạ vội sau 1-2 câu)
    answered_count = len(recent)
    if answered_count < MIN_ANSWERS_FOR_LEVEL_UPDATE:
        remaining = MIN_ANSWERS_FOR_LEVEL_UPDATE - answered_count
        return {
            "ok": True,
            "updated": False,
            "previous_level": current_level,
            "new_level": current_level,
            "evaluated_count": answered_count,
            "required_count": MIN_ANSWERS_FOR_LEVEL_UPDATE,
            "message": (
                f"Chưa đủ dữ liệu để cập nhật trình độ {current_level} "
                f"(mới làm {answered_count}/{MIN_ANSWERS_FOR_LEVEL_UPDATE} câu ở mức này). "
                f"Cần làm thêm ít nhất {remaining} câu nữa."
            ),
        }

    # Bước 6: Tính tỷ lệ chính xác và áp dụng luật cứng tăng / giảm / giữ nguyên trình độ
    correct_count = sum(1 for item in recent if item["is_correct"])
    accuracy = round(100.0 * correct_count / answered_count, 1)
    current_idx = VALID_LEVELS.index(current_level)

    if accuracy >= LEVEL_UP_ACCURACY:
        if current_idx < len(VALID_LEVELS) - 1:
            new_level = VALID_LEVELS[current_idx + 1]
            reason = "level_up"
            message = (
                f"Chúc mừng! Bạn đạt {correct_count}/{answered_count} câu ({accuracy}%) ở mức {current_level}, "
                f"trình độ đã được nâng từ {current_level} lên {new_level}."
            )
        else:
            return {
                "ok": True,
                "updated": False,
                "previous_level": current_level,
                "new_level": current_level,
                "evaluated_count": answered_count,
                "correct_count": correct_count,
                "accuracy": accuracy,
                "reason": "already_max_level",
                "message": (
                    f"Bạn đạt {correct_count}/{answered_count} câu ({accuracy}%) ở mức {current_level} "
                    f"— đây đã là mức cao nhất hiện có của hệ thống."
                ),
            }
    elif accuracy <= LEVEL_DOWN_ACCURACY:
        if current_idx > 0:
            new_level = VALID_LEVELS[current_idx - 1]
            reason = "level_down"
            message = (
                f"Bạn đạt {correct_count}/{answered_count} câu ({accuracy}%) ở mức {current_level}, "
                f"hệ thống điều chỉnh trình độ từ {current_level} xuống {new_level} để bạn củng cố nền tảng."
            )
        else:
            return {
                "ok": True,
                "updated": False,
                "previous_level": current_level,
                "new_level": current_level,
                "evaluated_count": answered_count,
                "correct_count": correct_count,
                "accuracy": accuracy,
                "reason": "already_min_level",
                "message": (
                    f"Bạn đạt {correct_count}/{answered_count} câu ({accuracy}%) ở mức {current_level} "
                    f"(mức cơ bản nhất). Hãy tiếp tục luyện thêm ở mức {current_level}."
                ),
            }
    else:
        return {
            "ok": True,
            "updated": False,
            "previous_level": current_level,
            "new_level": current_level,
            "evaluated_count": answered_count,
            "correct_count": correct_count,
            "accuracy": accuracy,
            "reason": "keep_level",
            "message": (
                f"Bạn đạt {correct_count}/{answered_count} câu ({accuracy}%) ở mức {current_level} — "
                f"tiếp tục giữ nguyên mức {current_level} và luyện thêm (đạt >= {int(LEVEL_UP_ACCURACY)}% để lên cấp)."
            ),
        }

    # Bước 7: Ghi trình độ mới lên Firestore (cùng document với /home và /placement trong app.py)
    try:
        _user_level_doc(uid).set(
            {
                "level": new_level,
                "previous_level": current_level,
                "updated_at": firestore.SERVER_TIMESTAMP,
                "updated_reason": reason,
            },
            merge=True,
            retry=None,
            timeout=5,
        )
    except (GoogleAPIError, FirebaseError, RuntimeError) as error:
        return {
            "ok": False,
            "error": f"Không thể cập nhật trình độ mới ({new_level}) lên Firebase: {error}",
        }

    # Bước 8: Trả kết quả cập nhật chi tiết về cho LLM thông báo cho người học
    return {
        "ok": True,
        "updated": True,
        "previous_level": current_level,
        "new_level": new_level,
        "evaluated_count": answered_count,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "reason": reason,
        "message": message,
    }


# ================= KHAI BÁO SCHEMA CHO LLM =================
# Danh sách mô tả tất cả tool theo chuẩn OpenAI Function Calling (Ollama đọc trực tiếp).
# Khi làm thêm Tool 5 -> Tool 6, chỉ cần thêm 1 mục vào list này.
def find_lesson_video(topic: str, level: str = "") -> dict:
    if not isinstance(topic, str) or not topic.strip():
        return {"ok": False, "error": "Bạn muốn xem video về chủ đề nào?"}
    topic = " ".join(topic.split())[:180]
    level = level.upper().strip() if isinstance(level, str) else ""
    level = level if level in VALID_LEVELS else ""
    catalog = json.loads(EXERCISES_PATH.with_name("lesson_videos.json").read_text(encoding="utf-8"))
    for lesson in catalog:
        if level and level not in lesson["levels"]:
            continue
        if not any(alias in topic.casefold() for alias in lesson["topics"]):
            continue
        return {"ok": True, "reply": f"{lesson['title']} · {lesson['channel']}",
                "video": {"url": "https://www.youtube.com/watch?v=" + lesson["id"],
                          "label": "Xem video trên YouTube"}}
    query = " ".join(filter(None, ["English lesson", topic, level]))
    return {"ok": True, "reply": f"Tìm bài học về {topic}" + (f" ở mức {level}." if level else "."),
            "video": {"url": "https://www.youtube.com/results?" + urlencode({"search_query": query}),
                      "label": "Tìm video trên YouTube"}}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "submit_practice_quiz",
        "description": "Chấm và xét mức khi học sinh đã gửi đủ đáp án cho toàn bộ đề 10 câu. Chỉ dùng các đáp án học sinh thực sự nộp.",
        "parameters": {"type": "object", "properties": {
            "ids": {"type": "array", "items": {"type": "string"}},
            "choices": {"type": "array", "items": {"type": "string"}}
        }, "required": ["ids", "choices"]}
    }},
    {"type": "function", "function": {
        "name": "find_lesson_video",
        "description": "Tìm video YouTube khi học sinh muốn xem bài học. Dùng chủ đề được hỏi và mức hiện tại hoặc mức học sinh yêu cầu.",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string"}, "level": {"type": "string", "enum": VALID_LEVELS}
        }, "required": ["topic"]}
    }},
    {
        "type": "function",
        "function": {
            "name": "predict_level",
            "description": (
                "Dự đoán trình độ tiếng Anh CEFR (A1, A2, B1, B2) của một đoạn văn tiếng Anh "
                "do người học viết bằng mô hình học máy. Chỉ gọi khi người học gửi đoạn văn "
                "tiếng Anh đủ dài (tối thiểu 20 từ) để đánh giá trình độ."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Đoạn văn tiếng Anh cần đánh giá trình độ (từ 20 từ đến 2.000 ký tự).",
                    }
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_level",
            "description": (
                "Lấy trình độ tiếng Anh CEFR hiện tại (A1, A2, B1, B2) đã lưu trên Firebase "
                "của người học đang đăng nhập. Gọi khi người học hỏi trình độ hiện tại của mình "
                "hoặc khi cần biết trình độ để chọn bài tập / cách giải thích phù hợp."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_exercise",
            "description": (
                "Lấy 10 câu bài tập ngữ pháp trắc nghiệm từ ngân hàng câu hỏi theo trình độ CEFR "
                "(A1, A2, B1, B2). Nếu người học yêu cầu bài tập 'phù hợp với trình độ của tôi' "
                "mà chưa nêu trình độ, hãy gọi get_user_level trước rồi truyền trình độ đó vào đây. "
                "Khi hiển thị cho người học, giữ kèm mã exercise_id và các lựa chọn A/B/C, "
                "không tự tiết lộ đáp án trước khi người học trả lời."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "string",
                        "enum": ["A1", "A2", "B1", "B2"],
                        "description": "Trình độ CEFR của bài tập cần lấy (A1, A2, B1 hoặc B2).",
                    },
                },
                "required": ["level"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_answer",
            "description": (
                "Kiểm tra đáp án người học nộp cho một câu bài tập dựa theo mã exercise_id "
                "(VD: A1_1, A2_3, B1_2) và tự động lưu kết quả vào lịch sử học. "
                "Nếu người học nộp nhiều câu cùng lúc, hãy gọi check_answer cho từng câu."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exercise_id": {
                        "type": "string",
                        "description": "Mã câu bài tập cần chấm (VD: A2_1, B1_3).",
                    },
                    "user_answer": {
                        "type": "string",
                        "description": "Đáp án người học chọn: chữ cái A/B/C hoặc nội dung phương án (VD: 'A' hoặc 'visited').",
                    },
                },
                "required": ["exercise_id", "user_answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_learning_history",
            "description": (
                "Lấy lịch sử làm bài gần nhất cùng thống kê số câu đúng/sai và tỷ lệ chính xác "
                "của người học đang đăng nhập từ Firebase. Gọi khi người học hỏi về tiến độ, "
                "kết quả các bài đã làm, điểm yếu hoặc trước khi đánh giá lên trình độ."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Số lượt làm bài gần nhất cần lấy (mặc định 10, tối đa 50).",
                    },
                    "level": {
                        "type": "string",
                        "enum": ["A1", "A2", "B1", "B2"],
                        "description": "Tùy chọn: chỉ lọc lịch sử làm bài thuộc trình độ cụ thể (A1, A2, B1 hoặc B2).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_user_level",
            "description": (
                "Đánh giá kết quả làm bài gần nhất trên Firebase và cập nhật trình độ CEFR "
                "(A1-B2) cho người học theo quy tắc hệ thống (đủ 5 câu ở trình độ hiện tại: "
                ">= 80% tăng 1 bậc, <= 40% giảm 1 bậc). Chỉ truyền initial_level khi người học "
                "chưa có trình độ nào trên Firebase và vừa được đánh giá bằng predict_level."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "initial_level": {
                        "type": "string",
                        "enum": ["A1", "A2", "B1", "B2"],
                        "description": (
                            "Tùy chọn: chỉ dùng để lưu trình độ khởi đầu nếu người học chưa có trình độ trên Firebase."
                        ),
                    }
                },
                "required": [],
            },
        },
    },
]


# ================= ĐĂNG KÝ & ĐIỀU PHỐI TOOL =================
# Bảng ánh xạ "tên tool (string)" -> hàm Python thực thi tương ứng.
TOOL_REGISTRY = {
    "submit_practice_quiz": submit_practice_quiz,
    "find_lesson_video": find_lesson_video,
    "predict_level": predict_level,
    "get_user_level": get_user_level,
    "generate_exercise": generate_exercise,
    "check_answer": check_answer,
    "get_learning_history": get_learning_history,
    "update_user_level": update_user_level,
}

# Các tool cần nhận `user` từ phiên đăng nhập backend (LLM không tự truyền uid)
USER_SCOPED_TOOLS = {
    "submit_practice_quiz",
    "get_user_level",
    "check_answer",
    "get_learning_history",
    "update_user_level",
}


def execute_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    user: dict[str, Any] | None = None,
) -> str:
    """Thực thi tool theo tên và trả về chuỗi JSON để đưa lại cho LLM."""
    # Bước 1: Tìm hàm Python tương ứng trong TOOL_REGISTRY
    tool_fn = TOOL_REGISTRY.get(name)
    if tool_fn is None:
        return json.dumps(
            {"ok": False, "error": f"Tool không tồn tại: {name}"},
            ensure_ascii=False,
        )

    # Bước 2: Chuẩn hóa tham số thành bản sao dict để không sửa dữ liệu gốc
    args = dict(arguments) if isinstance(arguments, dict) else {}

    # Bước 3: Nếu tool thuộc nhóm cần phiên đăng nhập, backend tự gắn `user` vào
    if name in USER_SCOPED_TOOLS:
        args.pop("user", None)  # Chặn trường hợp LLM tự bịa tham số user
        args["user"] = user

    # Bước 4: Gọi hàm thực thi và bắt mọi lỗi tham số/runtime để trả JSON cho LLM
    try:
        result = tool_fn(**args)
    except TypeError as error:
        result = {"ok": False, "error": f"Tham số không hợp lệ cho tool {name}: {error}"}
    except Exception as error:
        result = {"ok": False, "error": f"Lỗi khi chạy tool {name}: {error}"}

    # Bước 5: Đóng gói kết quả dict -> chuỗi JSON (giữ nguyên tiếng Việt có dấu)
    return json.dumps(result, ensure_ascii=False)
