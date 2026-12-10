import json
import re
import sys
from pathlib import Path
from typing import Any

from openai import APIError, OpenAI

from tools import find_lesson_video, review_current_quiz, merge_quiz_correction, grade_quiz_choices, recent_quiz_items, recent_quiz_answers, TOOL_SCHEMAS, VALID_LEVELS, execute_tool, generate_exercise, get_user_level

sys.stdout.reconfigure(encoding="utf-8")

# Kết nối tới Ollama local qua giao thức tương thích OpenAI
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3.5:4b"
MAX_TOOL_STEPS = 5  # Giới hạn tối đa số vòng gọi tool để tránh lặp vô hạn


# ================= SYSTEM PROMPT =================

def load_prompt() -> str:
    """Đọc nội dung hướng dẫn vai trò gia sư từ file English_prompt.txt."""
    prompt_path = Path(__file__).parent / "prompts" / "English_prompt.txt"
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def build_system_prompt() -> str:
    """Ghép system prompt gốc với quy tắc trả lời ngắn gọn và quy tắc dùng tool."""
    return load_prompt() + (
        "\n\nTrả lời ngắn gọn bằng tiếng Việt. Khi giải thích cả đề, đi lần lượt "
        "đến câu cuối. Mỗi câu nêu đáp án và lý do ngữ pháp trong 1–2 câu, "
        "trừ khi người học yêu cầu phân tích chi tiết hơn."
        "\n\n# QUY TẮC SỬ DỤNG TOOL\n"
        "- Chỉ gọi tool khi yêu cầu của người học thực sự cần công cụ đó "
        "(ví dụ: đánh giá trình độ đoạn văn tiếng Anh, tra cứu/cập nhật trình độ, "
        "lấy hoặc chấm bài tập, xem lịch sử học).\n"
        "- Với câu hỏi giải thích ngữ pháp thông thường, trả lời trực tiếp không cần gọi tool.\n"
        "- Không tự bịa kết quả của tool; luôn dựa vào dữ liệu tool trả về để trả lời."
    )


# ================= HỖ TRỢ PARSE THAM SỐ TOOL =================

def _parse_tool_arguments(raw_arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Chuyển chuỗi JSON arguments từ LLM thành dict an toàn.

    Trả về (dict_tham_so, None) nếu hợp lệ, hoặc (None, thong_bao_loi) nếu lỗi.
    """
    # Trường hợp 1: SDK/model đã trả sẵn dict
    if isinstance(raw_arguments, dict):
        return raw_arguments, None

    # Trường hợp 2: Tool không có tham số (chuỗi rỗng hoặc None)
    if not raw_arguments:
        return {}, None

    # Trường hợp 3: Kiểu dữ liệu không phải chuỗi JSON
    if not isinstance(raw_arguments, str):
        return None, "Tham số tool không phải chuỗi JSON hợp lệ."

    # Trường hợp 4: Parse chuỗi JSON -> kiểm tra đúng dạng object {...}
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError as error:
        return None, f"Lỗi cú pháp JSON trong tham số tool: {error}"

    if not isinstance(parsed, dict):
        return None, "Tham số tool phải là một JSON object."

    return parsed, None


# ================= VÒNG LẶP AGENT DÙNG CHUNG =================

def format_quiz(quiz):
    lines = [f"Bài tập {quiz['level']}"]
    for item in quiz["exercises"]:
        lines.append(f"\n{item['exercise_id']}. {item['question']}")
        lines.extend(f"{opt['label']}. {opt['text']}" for opt in item["options"])
    return "\n".join(lines)


def complete_reply(messages, choice):
    """Nếu Ollama báo hết token, giữ phần đã viết và xin phần tiếp theo."""
    reply = (choice.message.content or "").strip()
    for _ in range(2):
        if choice.finish_reason != "length":
            return reply
        followup = [
            *messages,
            {"role": "assistant", "content": reply},
            {"role": "user", "content": "Viết tiếp đúng chỗ vừa dừng đến hết yêu cầu ban đầu. "
                                        "Không lặp phần đã giải thích."},
        ]
        try:
            response = client.with_options(max_retries=0).chat.completions.create(
                model=MODEL, reasoning_effort="none", max_tokens=1024,
                timeout=90.0, messages=followup,
            )
        except APIError:
            break
        choice = response.choices[0]
        continuation = (choice.message.content or "").strip()
        if not continuation or reply.endswith(continuation):
            break
        reply += "\n" + continuation
    else:
        if choice.finish_reason != "length":
            return reply
    return reply + "\n\nPhần giải thích còn tiếp. Bạn có thể nhắn “tiếp tục”."


def run_agent_loop(
    messages: list[dict[str, Any]],
    user: dict[str, Any] | None = None,
    max_steps: int = MAX_TOOL_STEPS,
    verbose: bool = True,
) -> str | dict:
    """Vòng lặp Agent dùng chung cho mọi tool đã đăng ký trong tools.py.

    Luồng tổng quát:
      Gửi messages + TOOL_SCHEMAS lên LLM
        -> Nếu LLM trả lời thẳng (không gọi tool) => kết thúc, trả câu trả lời.
        -> Nếu LLM yêu cầu gọi tool => chạy execute_tool() -> nhét kết quả vào messages
           -> quay lại đầu vòng lặp để LLM đọc kết quả và quyết định bước tiếp theo.
    """
    for step in range(1, max_steps + 1):
        # BƯỚC 1: Gửi lịch sử messages hiện tại + danh sách tool (TOOL_SCHEMAS) cho LLM suy luận
        response = client.with_options(max_retries=0).chat.completions.create(
            model=MODEL,
            reasoning_effort="none",
            max_tokens=1024,  # Đủ dài cho cả JSON tham số tool lẫn câu trả lời cuối
            timeout=90.0,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",  # Để LLM tự quyết định: trả lời thẳng hay gọi tool
        )

        # BƯỚC 2: Đọc phản hồi của LLM ở vòng hiện tại
        assistant_msg = response.choices[0].message
        tool_calls = assistant_msg.tool_calls or []

        # BƯỚC 3 (ĐIỀU KIỆN DỪNG): Nếu LLM không yêu cầu gọi tool nào
        # -> đã có câu trả lời cuối cùng cho người dùng, thoát vòng lặp ngay
        if not tool_calls:
            return complete_reply(messages, response.choices[0])

        # BƯỚC 4: Nếu LLM có yêu cầu gọi tool, phải lưu lại chính message assistant đó
        # vào danh sách `messages` (bắt buộc theo chuẩn OpenAI trước khi thêm role="tool")
        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id or f"call_{step}_{idx}",
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for idx, tc in enumerate(tool_calls)
                ],
            }
        )

        # BƯỚC 5: Lần lượt thực thi từng tool mà LLM yêu cầu
        # (dùng vòng for nên tự hỗ trợ khi LLM gọi 1 hoặc nhiều tool trong cùng 1 lượt)
        for idx, tc in enumerate(tool_calls):
            call_id = tc.id or f"call_{step}_{idx}"
            tool_name = tc.function.name

            # 5a. Chuyển chuỗi JSON tham số của LLM thành dict Python
            args, parse_error = _parse_tool_arguments(tc.function.arguments)

            # 5b. Nếu JSON lỗi thì báo lỗi ngược lại cho LLM; ngược lại chạy hàm Python thật
            if parse_error:
                tool_output = json.dumps({"ok": False, "error": parse_error}, ensure_ascii=False)
            else:
                tool_output = execute_tool(tool_name, args, user=user)

            # 5c. In log ra terminal để dễ quan sát Agent đang gọi tool gì ở bước mấy
            if verbose:
                print(f"[Agent step {step}] {tool_name}({args}) -> {tool_output}")

            if tool_name == "find_lesson_video":
                video = json.loads(tool_output)
                if video.get("ok"):
                    return video
            if tool_name == "generate_exercise":
                quiz = json.loads(tool_output)
                if quiz.get("ok"):
                    return format_quiz(quiz)

            # 5d. Gửi kết quả tool (role="tool", khớp đúng tool_call_id) vào `messages`
            #     rồi quay lại BƯỚC 1 ở vòng lặp kế tiếp để LLM đọc kết quả này
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": tool_output,
                }
            )

    # BƯỚC 6 (AN TOÀN): Nếu chạy hết max_steps mà LLM vẫn chưa dừng gọi tool,
    # gọi thêm 1 lượt KHÔNG truyền `tools` để ép LLM tổng hợp dữ liệu đã có thành câu trả lời
    final_response = client.with_options(max_retries=0).chat.completions.create(
        model=MODEL,
        reasoning_effort="none",
        max_tokens=1024,
        timeout=90.0,
        messages=messages,
    )
    return complete_reply(messages, final_response.choices[0])


# ================= HÀM CHAT CHÍNH =================

def chat(
    user_message: str,
    user: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    quiz_selections=None,
) -> str | dict:
    """Điểm vào chính cho cả Terminal và Flask (/api/chat)."""
    # Bước 1: Tạo danh sách messages bắt đầu bằng system prompt
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt()},
    ]

    command = " ".join(user_message.casefold().split()).rstrip(".!?")
    if re.search(r"\b(?:xem lại bài|chữa bài|sửa bài|kiểm tra bài vừa làm)\b", command):
        # Nếu đã nộp qua chat, dùng kết quả gần nhất thuộc đúng đề.
        for turn in reversed(history or []):
            if turn["role"] != "assistant":
                continue
            content = turn["content"]
            if content.startswith("Bài tập "):
                break
            if content.startswith("Câu 1:") and "\nKết quả:" in content:
                return content
        if quiz_selections:
            return review_current_quiz(quiz_selections)
        if recent_quiz_items(history or []):
            return "Bạn hãy gửi các đáp án theo thứ tự của đề vừa giao để mình chấm và chỉ ra câu cần sửa."
        return "Mình chưa thấy bài làm trong cuộc trò chuyện này. Bạn hãy gửi bài muốn xem lại."

    if history and re.fullmatch(r"[a-z](?:[\s,;/–—-]+[a-z])*", command):
        choices = re.findall("[A-Z]", command.upper())
        items = recent_quiz_items(history)
        if items:
            previous = history[-1]
            if previous["role"] == "assistant":
                choices = merge_quiz_correction(items, choices, previous["content"])
            return grade_quiz_choices(items, choices, user)
        messages[0]["content"] += (
            "\nNgười học gửi các lựa chọn theo thứ tự từng câu của đề gần nhất. "
            "Hãy dùng đề trong lịch sử để chấm từng câu hoặc báo rõ số đáp án còn thiếu."
        )

    if history and command in {"cho đáp án", "đáp án", "cho mình đáp án", "cho tôi đáp án",
                               "cho đáp án đi", "cho đáp án bài vừa rồi", "cho t đáp án"}:
        key = recent_quiz_answers(history)
        if key:
            return key

    if user:
        # Mỗi request web là một lượt mới. Đọc mức của chính tài khoản đang chat.
        profile = get_user_level(user)
        level = profile.get("level")
        video_request = re.fullmatch(
            r"(?:(?:tôi|mình|tớ|em|t) )?(?:(?:muốn xem|xem|tìm|cho mình xem|cho em xem) )"
            r"(?:video|clip)(?: youtube)?(?: về)? (.+)", command)
        if video_request:
            topic = video_request.group(1)
            requested_level = re.search(r"\b(a1|a2|b1|b2)\b", topic)
            return find_lesson_video(topic, requested_level.group() if requested_level else level)
        if command in {"giao bài tập", "cho mình bài tập", "cho tôi bài tập", "giao bài tập cho mình"}:
            if not profile.get("ok"):
                return "Chưa đọc được mức luyện tập. Bạn hãy thử lại."
            if level not in VALID_LEVELS:
                return "Bạn hãy làm bài kiểm tra đầu vào để mình chọn bài phù hợp."
            quiz = generate_exercise(level)
            if not quiz["ok"]:
                return quiz["error"]
            return format_quiz(quiz)

        if level in VALID_LEVELS:
            messages[0]["content"] += (
                f"\nMức luyện tập đã lưu của học sinh là {level}. Khi được yêu cầu giao bài, "
                "hãy gọi generate_exercise ngay với mức này, trừ khi học sinh yêu cầu mức khác. "
                "Không hỏi lại trình độ."
            )

    # Bước 2: Nối thêm lịch sử hội thoại cũ (nếu có)
    if history:
        messages.extend(history)

    # Bước 3: Thêm câu hỏi mới nhất của người dùng
    messages.append({"role": "user", "content": user_message})

    # Bước 4: Đẩy vào vòng lặp Agent (kèm thông tin `user` từ Firebase session nếu có)
    return run_agent_loop(messages, user=user)


# ================= KIỂM THỬ TRÊN TERMINAL =================

if __name__ == "__main__":
    print(f"English Grammar Tutor ({MODEL}) - Tools: {[t['function']['name'] for t in TOOL_SCHEMAS]}")

    while True:
        question = input("\nYou: ")
        if question.lower() == "exit":
            break

        print("\nAI Tutor:", chat(question))
