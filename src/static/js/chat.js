const form = document.querySelector("#chat-form");
const input = document.querySelector("#chat-input");
const send = document.querySelector("#chat-send");
const exercise = document.querySelector("#chat-exercise");
const messages = document.querySelector("#chat-messages");
const statusMessage = document.querySelector("#chat-status");
const errorMessage = document.querySelector("#chat-error");

function buildTutorReply(text) {
    const body = document.createElement("div");
    body.className = "tutor-reply";

    for (const line of text.split(/\r?\n/)) {
        if (/^\s*(?:\* *){3,}$/.test(line)) {
            body.append(document.createElement("hr"));
            continue;
        }

        const heading = line.match(/^ {0,3}#{1,6}[ \t]+(.+)$/);
        const row = document.createElement(heading ? "h3" : "div");
        const content = heading ? heading[1] : line;
        const parts = content.split(/(\*{3}[^*\n]+\*{3}|\*{2}[^*\n]+\*{2}|\*[^*\n]+\*)/);

        for (const [index, part] of parts.entries()) {
            if (index % 2 === 0) {
                row.append(document.createTextNode(part));
                continue;
            }

            const marker = part.match(/^\*{1,3}/)[0];
            const emphasis = document.createElement(marker.length === 1 ? "em" : "b");
            emphasis.textContent = part.slice(marker.length, -marker.length);
            if (marker.length === 3) {
                const italic = document.createElement("em");
                italic.append(emphasis);
                row.append(italic);
            } else {
                row.append(emphasis);
            }
        }

        if (!content.trim()) {
            row.append(document.createElement("br"));
        }
        body.append(row);
    }

    return body;
}

// Lưu các lượt đã hoàn tất trong tab hiện tại để hiểu câu hỏi tiếp nối.
const chatHistory = [];
let currentQuiz = null;

function renderQuiz(entry, questions) {
    const quiz = document.createElement("form");
    quiz.className = "exercise-quiz";
    const fields = questions.map(({ question, options }, index) => {
        const field = document.createElement("fieldset");
        const title = document.createElement("legend");
        title.textContent = `${index + 1}. ${question}`;
        field.append(title);
        options.forEach((option, i) => {
            const label = document.createElement("label");
            const radio = document.createElement("input");
            radio.type = "radio";
            radio.name = `question-${index}`;
            radio.value = String(i);
            radio.required = true;
            label.append(radio, document.createTextNode(" " + option));
            field.append(label);
        });
        quiz.append(field);
        return field;
    });
    const submit = document.createElement("button");
    submit.type = "submit";
    submit.className = "btn btn-purple";
    submit.textContent = "Chấm bài";
    const result = document.createElement("p");
    result.setAttribute("role", "status");
    quiz.append(submit, result);
    const selections = () => questions.map((question, i) => {
        const selected = fields[i].querySelector(":checked");
        return {
            id: question.exercise_id,
            choice: selected ? String.fromCharCode(65 + Number(selected.value)) : null,
        };
    });
    currentQuiz = selections;
    quiz.addEventListener("submit", async event => {
        event.preventDefault();
        if (submit.disabled) return;
        const answers = selections();
        submit.disabled = true;
        fields.forEach(field => { field.disabled = true; });
        result.textContent = "Đang chấm bài…";
        try {
            const response = await fetch(exercise.dataset.submitUrl, {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({ids: answers.map(a => a.id), choices: answers.map(a => a.choice)}),
            });
            if (response.status === 401) {
                window.location.assign(form.dataset.loginUrl);
                return;
            }
            const data = await response.json();
            if (!response.ok) throw new Error(data.error);
            result.style.whiteSpace = "pre-line";
            result.textContent = data.reply;
        } catch (error) {
            result.textContent = error.message || "Chưa chấm được bài. Bạn hãy thử lại.";
            submit.disabled = false;
            fields.forEach(field => { field.disabled = false; });
        }
    });
    entry.append(quiz);
    entry.scrollIntoView({block: "start"});
}

function appendMessage(author, text, fromUser = false) {
    const entry = document.createElement("div");
    entry.classList.add("chat-message");
    if (fromUser) {
        entry.classList.add("chat-message--user");
    }

    const label = document.createElement("strong");
    label.textContent = author;
    const body = fromUser ? document.createElement("p") : buildTutorReply(text);
    if (fromUser) {
        body.textContent = text;
    }

    entry.append(label, body);
    messages.append(entry);
    messages.scrollTop = messages.scrollHeight;
    return entry;
}

input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
        event.preventDefault();
        form.requestSubmit();
    }
});

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const draft = input.value;
    const assigning = event.submitter === exercise;
    const message = assigning ? "Giao bài tập" : draft.trim();
    if (!message || send.disabled) {
        return;
    }

    if (!assigning) input.value = "";
    input.readOnly = true;
    send.disabled = true;
    exercise.disabled = true;
    errorMessage.textContent = "";
    statusMessage.textContent = "Gia sư AI đang trả lời…";
    const pending = appendMessage("Bạn", message, true);
    let redirecting = false;
    let endpointMissing = false;

    try {
        const response = await fetch(assigning ? exercise.dataset.url : form.action, {
            method: "POST",
            credentials: "same-origin",
            headers: { "Content-Type": "application/json", Accept: "application/json" },
            body: JSON.stringify(assigning ? {} : { message, history: chatHistory, quiz: currentQuiz?.() }),
        });

        if (response.status === 401) {
            window.location.assign(form.dataset.loginUrl);
            redirecting = true;
            return;
        }

        endpointMissing = response.status === 404;
        if (!response.ok) {
            throw new Error("Chat request failed");
        }

        const data = await response.json();
        if (typeof data?.reply !== "string" || !data.reply.trim()) {
            throw new Error("Invalid chat reply");
        }
        const entry = appendMessage("Gia sư AI", data.reply);
        if (data.video) {
            const url = new URL(data.video.url);
            if (url.origin === "https://www.youtube.com" && ["/watch", "/results"].includes(url.pathname)) {
                const link = document.createElement("a");
                link.className = "btn btn-purple";
                link.href = url.href;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                link.textContent = data.video.label;
                entry.append(link);
            }
        }
        let context = data.reply;
        if (/^Bài tập (A1|A2|B1|B2)\b/.test(data.reply)) currentQuiz = null;
        if (assigning && data.questions) {
            renderQuiz(entry, data.questions);
            const items = data.questions.map(({ exercise_id, question, options }, index) => {
                const choices = options.map((option, i) => String.fromCharCode(65 + i) + ". " + option);
                return [String(index + 1) + ". " + exercise_id + ". " + question, ...choices].join("\n");
            });
            context += "\n" + items.join("\n");
        }
        chatHistory.push({ role: "user", content: message }, { role: "assistant", content: context });
        if (chatHistory.length > 12) chatHistory.splice(0, 2);
        if (assigning && data.needs_placement) {
            const link = document.createElement("a");
            link.href = exercise.dataset.placement;
            link.textContent = "Làm bài kiểm tra đầu vào";
            entry.append(link);
        }
    } catch {
        pending.remove();
        input.value = draft;
        errorMessage.textContent = endpointMissing
            ? "Dịch vụ trò chuyện chưa khả dụng."
            : "Không nhận được phản hồi. Bạn có thể thử gửi lại.";
    } finally {
        if (!redirecting) {
            statusMessage.textContent = "";
            input.readOnly = false;
            send.disabled = false;
            exercise.disabled = false;
            input.focus();
        }
    }
});
