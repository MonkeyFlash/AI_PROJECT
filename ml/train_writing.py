import json
import os
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from writing_features import writing_features


def main():
    root = Path(__file__).resolve().parent
    data = json.loads((root / "data/cefr_embeddings.json").read_text(encoding="utf-8"))
    rows, targets, prompts = [], [], []
    for sample in data["samples"]:
        xml = root / "data/cefr-asag-corpus/corpus/labelled" / sample["file"]
        body = ET.parse(xml).find("text/body")
        answer = "\n".join("".join(p.itertext()).strip() for p in body.findall("div[@type='answer']/p"))
        prompt = body.find("div[@type='question']/p")
        prompts.append(" ".join("".join(prompt.itertext()).split()))
        rows.append(writing_features(answer, sample["embedding"]))
        targets.append(sample["label"])

    X, y = np.asarray(rows), np.asarray(targets)
    width = len(data["samples"][0]["embedding"])
    # Chỉ chuẩn hóa các đặc trưng mới bằng dữ liệu của từng tập train.
    transform = ColumnTransformer([
        ("embedding", "passthrough", slice(0, width)),
        ("writing", StandardScaler(), slice(width, X.shape[1])),
    ], transformer_weights={"writing": 0.35})
    baseline = LogisticRegression(max_iter=1000, class_weight="balanced")
    model = make_pipeline(transform, LogisticRegression(max_iter=1000, class_weight="balanced"))

    # Hai mô hình dùng cùng các lượt kiểm tra, mỗi lượt giữ riêng trọn một đề.
    with threadpool_limits(limits=1):
        for name, estimator, features in [("old", baseline, X[:, :width]), ("new", model, X)]:
            pred = cross_val_predict(estimator, features, y, groups=prompts, cv=LeaveOneGroupOut())
            print(name, "accuracy", accuracy_score(y, pred), "macro_f1", f1_score(y, pred, average="macro"))
            daily = np.array(["daily habits" in p.lower() for p in prompts])
            print("daily", list(zip(y[daily].tolist(), pred[daily].tolist())))
        model.fit(X, y)

    target = root / "models/cefr_writing_v2.joblib"
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        joblib.dump({"classifier": model, "embedding_size": width, "embedding_model": data["model"]}, tmp_path)
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
