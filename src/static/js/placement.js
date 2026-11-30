const form = document.querySelector("#placement-form");
const progress = document.querySelector("#placement-progress");
const progressLabel = document.querySelector("#placement-progress-label");
const reviewButton = document.querySelector("#placement-review-button");
const review = document.querySelector("#placement-review");
const reviewTitle = document.querySelector("#placement-review-title");
const answerList = document.querySelector("#placement-answer-list");
const editButton = document.querySelector("#placement-edit");
const submitButton = document.querySelector("#placement-submit");
const submitStatus = document.querySelector("#placement-submit-status");
const submitError = document.querySelector("#placement-submit-error");
const result = document.querySelector("#placement-result");
const resultTitle = document.querySelector("#placement-result-title");
const score = document.querySelector("#placement-score");
const breakdown = document.querySelector("#placement-breakdown");

function updateProgress() {
    const answered = form.querySelectorAll("input:checked").length;
    progress.value = answered;
    progressLabel.textContent = "Đã trả lời " + answered + "/" + progress.max + " câu";
}

document.querySelector("#placement-status").hidden = false;
reviewButton.hidden = false;
updateProgress();
form.addEventListener("change", updateProgress);

form.addEventListener("submit", (event) => {
    event.preventDefault();
    answerList.replaceChildren();
    for (const answer of form.querySelectorAll("input:checked")) {
        const item = document.createElement("li");
        const question = document.createElement("strong");
        question.textContent = answer.closest("fieldset").querySelector("legend span").textContent;
        question.lang = "en";
        const choice = document.createElement("span");
        choice.textContent = answer.nextElementSibling.textContent;
        choice.lang = "en";
        item.append(question, choice);
        answerList.append(item);
    }

    form.hidden = true;
    review.hidden = false;
    reviewTitle.focus();
});

editButton.addEventListener("click", () => {
    review.hidden = true;
    form.hidden = false;
    reviewButton.focus();
});

submitButton.addEventListener("click", async () => {
    if (submitButton.disabled) {
        return;
    }

    submitButton.disabled = true;
    editButton.disabled = true;
    submitError.textContent = "";
    submitStatus.textContent = "Đang chấm bài…";

    try {
        const answers = Object.fromEntries(
            Array.from(new FormData(form), ([id, choice]) => [id, Number(choice)]),
        );
        const response = await fetch(form.action, {
            method: "POST",
            credentials: "same-origin",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ answers }),
        });

        if (response.status === 401) {
            window.location.assign(form.dataset.loginUrl);
            return;
        }

        const data = await response.json();
        if (!response.ok) {
            submitError.textContent = data.error || "Không thể chấm bài lúc này. Hãy thử lại.";
            return;
        }

        const formattedScore = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 }).format(data.score);
        score.textContent = formattedScore + "/10 · Đúng " + data.correct + "/" + data.total + " câu";
        breakdown.replaceChildren();
        for (const topic of data.breakdown) {
            const item = document.createElement("li");
            item.textContent = topic.name + " · " + topic.correct + "/" + topic.total + " câu đúng";
            breakdown.append(item);
        }

        review.hidden = true;
        result.hidden = false;
        resultTitle.focus();
    } catch {
        submitError.textContent = "Không thể chấm bài lúc này. Hãy thử lại.";
    } finally {
        submitStatus.textContent = "";
        submitButton.disabled = false;
        editButton.disabled = false;
    }
});
