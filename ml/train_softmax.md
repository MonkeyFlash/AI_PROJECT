# Phân loại độ khó câu tiếng Anh với CEFR-SP

## 1. Đọc một câu từ CEFR-SP

Mỗi dòng có ba cột cách nhau bằng tab. Cột đầu là câu tiếng Anh, hai cột sau là đánh giá của hai người chấm. Với `Is that your bike ?`, cả hai nhãn đều là `1`, tương ứng với độ khó đọc A1.

## 2. Lấy câu và nhãn cho ba tập

`load_split()` đọc cả SCoRE và Wiki-Auto, giữ câu khi hai người chấm đồng ý ở một trong bốn mức A1, A2, B1, B2. Giữ nguyên cách chia của tác giả thu được 2.749 câu train, 440 câu validation và 486 câu test. Mỗi câu và nhãn tương ứng được thêm vào hai danh sách cùng thứ tự.

## 3. Tạo embedding cho từng câu

`make_embeddings()` gửi từng lô 16 câu tới BGE-M3 qua Ollama. Một câu tạo một vector gồm 1.024 số. Vì thế `X_train.shape` là `(2749, 1024)`, còn `y_train` chứa 2.749 nhãn.

## 4. Train mô hình dùng embedding

`model.fit(X_train, y_train)` học trọng số từ 2.749 câu train. Con số 133 trong comment là của bộ dữ liệu cũ. Logistic Regression đa lớp học một hàng trọng số cho mỗi mức, nên `coef_.shape` là `(4, 1024)`. `predict()` dùng các trọng số đó để chọn nhãn.

## 5. Chọn cấu hình bằng validation

So sánh Logistic mặc định với `class_weight="balanced"` trên cùng 440 câu. Macro F1 cho bốn lớp trọng số ngang nhau khi tính điểm. Bản mặc định đạt 0,511, bản cân bằng đạt 0,493, nên `chosen_model` là bản mặc định.

## 6. Đánh giá mô hình ban đầu trên test

`chosen_model.predict(X_test)` dự đoán 486 nhãn. So với `y_test`, mô hình đạt 58,8% accuracy và 0,458 Macro F1. Recall A1 bằng 0 vì cả 37 câu A1 đều bị xếp sang lớp khác.

## 7. Đọc hàng A1 của ma trận nhầm lẫn

Hàng là nhãn thật, cột là nhãn dự đoán theo thứ tự A1, A2, B1, B2. `matrix[0]` cho biết 37 câu A1 thật được phân vào những lớp nào. Tổng bốn số ở hàng này phải bằng 37.

## 8. Kiểm tra phân bố lớp

`Counter(y_train)` và `Counter(y_valid)` đếm số câu theo từng mức. Train chỉ có 47 câu A1. Ít ví dụ là một nguyên nhân có thể khiến A1 khó học. `chosen_model.class_weight` cho biết cấu hình đã chọn.

## 9. Thêm số từ và độ dài trung bình của từ

`word_features()` trả về hai số. Ví dụ `Is that your bike ?` có 4 từ và trung bình 3,5 chữ cái mỗi từ. `scaler.fit_transform()` học cách chuẩn hóa từ train. Valid và test dùng lại scaler qua `transform()`. Ghép hai cột với embedding tạo 1.026 đặc trưng.

## 10. Train lại và so trên validation

`model_plus.fit(X_train_plus, y_train)` học lại với 1.026 đặc trưng. Cùng cấu hình Logistic mặc định, Macro F1 validation tăng từ 0,511 lên 0,572 sau khi thêm hai đặc trưng.

## 11. Đọc kết quả validation theo từng lớp

`classification_report()` cho biết precision, recall, F1 và số câu thật của từng lớp. Ở A1, recall 0,125 tương ứng 5/40 câu đúng. Precision 1,000 nghĩa là cả 5 lần mô hình dự đoán A1 đều đúng.

## 12. So sánh trên 486 câu test

Bản mới đạt 64,2% accuracy và 0,497 Macro F1 trên cùng tập test đã xem khi thử nghiệm. Kết quả tăng từ 286 lên 312 câu đúng. Riêng A1 vẫn đúng 0/37 câu. Các chỉ số này đo độ khó ở cấp câu.

## 13. Lưu mô hình và kiểm tra tải lại

Lưu `model_plus`, scaler, tên embedding và thứ tự hai đặc trưng vào `cefr_sp_logistic.joblib`. Khi dùng lại, câu mới cần đi qua cùng cách tính và chuẩn hóa đặc trưng. Phép `assert` cuối kiểm tra nhãn sau khi tải lại khớp với dự đoán trước khi lưu.
