import math
import re
from collections import Counter


def writing_features(text, embedding):
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())
    count = max(len(words), 1)
    sentences = max(len(re.findall(r"[.!?]+(?:\s|$)", text)), 1)
    frequencies = Counter(words)
    connectors = {"because", "although", "while", "which", "unless", "however", "when", "since"}
    # Bổ sung tín hiệu về cấu trúc câu, độ lặp từ và cách dùng từ.
    return [*embedding, math.log1p(count), count / sentences,
            sum(map(len, words)) / count, sum(len(w) >= 7 for w in words) / count,
            sum(n * (n - 1) for n in frequencies.values()) / (count * max(count - 1, 1)),
            sum(w in connectors for w in words) / count,
            text.count(",") / count, len(re.findall(r"\bi\b", text)) / count]
