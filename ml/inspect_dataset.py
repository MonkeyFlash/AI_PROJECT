from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET


# Nguồn CEFR-ASAG: mỗi file XML trong labelled chứa một bài viết đã được giám khảo chấm.
CORPUS_DIR = Path(__file__).resolve().parent / "data" / "cefr-asag-corpus" / "corpus"
# Phạm vi bài toán là phân loại ba mức bài viết.
TARGET_LEVELS = ("A1", "A2", "B1")


def read_sample(path: Path) -> tuple[str, str, str]:
    body = ET.parse(path).getroot().find("text/body")
    if body is None:
        raise ValueError(f"Missing text/body in {path.name}")

    # Ghép các đoạn trong answer theo thứ tự, giữ nguyên lỗi trong bài của học viên.
    paragraphs = body.findall("div[@type='answer']/p")
    answer = "\n".join("".join(paragraph.itertext()).strip() for paragraph in paragraphs)
    question_level = (body.findtext("div[@type='question']/label/span") or "").strip()

    # Lấy y từ majority-vote của giám khảo. question_level chỉ mô tả mức của đề.
    label = (body.findtext("div[@type='grading']/label[@subtype='majority-vote']/span") or "").strip()
    return answer, question_level, label


def main() -> None:
    labelled_dir = CORPUS_DIR / "labelled"
    files = sorted(labelled_dir.glob("*.xml"))
    if not files:
        raise SystemExit(f"No labelled XML files found in {labelled_dir}")

    answer, question_level, label = read_sample(labelled_dir / "0001.xml")
    print("File mau: 0001.xml")
    print(f"Bai viet: {answer[:100]}...")
    print(f"Muc de bai: {question_level}")
    print(f"Nhan giam khao: {label}")

    # Đếm bài theo nhãn để biết lớp nào có ít mẫu trước khi chia dữ liệu.
    counts = Counter()
    skipped = 0
    for path in files:
        text, _, level = read_sample(path)
        if text.strip() and level:
            counts[level] += 1
        else:
            skipped += 1

    print(f"\nSo file labelled: {len(files)}")
    print(f"Bo qua do thieu bai viet hoac nhan: {skipped}")
    print("Phan bo nhan: " + ", ".join(f"{level}={count}" for level, count in sorted(counts.items())))
    print(f"Tong A1/A2/B1: {sum(counts[level] for level in TARGET_LEVELS)}")


if __name__ == "__main__":
    main()
