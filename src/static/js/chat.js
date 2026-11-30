const form = document.querySelector("#chat-form");
const input = document.querySelector("#chat-input");
const send = document.querySelector("#chat-send");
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
    const message = draft.trim();
    if (!message || send.disabled) {
        return;
    }

    input.value = "";
    input.readOnly = true;
    send.disabled = true;
    errorMessage.textContent = "";
    statusMessage.textContent = "Gia sư AI đang trả lời…";
    const pending = appendMessage("Bạn", message, true);
    let redirecting = false;
    let endpointMissing = false;

    try {
        const response = await fetch(form.action, {
            method: "POST",
            credentials: "same-origin",
            headers: { "Content-Type": "application/json", Accept: "application/json" },
            body: JSON.stringify({ message }),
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
        appendMessage("Gia sư AI", data.reply);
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
            input.focus();
        }
    }
});
