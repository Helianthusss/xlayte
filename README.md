# Carotid Plaque Presence Prediction (Clean Pipeline)

Dự án này triển khai mô hình học máy (XGBoost) nhằm dự đoán sự hiện diện của mảng bám động mạch cảnh (`Plaque_present`) dựa trên các chỉ số sinh hóa máu và đo đạc lâm sàng cơ bản. 

Đặc biệt, hệ thống được thiết kế để đảm bảo **Không rò rỉ dữ liệu (Zero Data Leakage)**: loại bỏ hoàn toàn các thông tin chỉ có sau chẩn đoán (như tính chất cản quang của mảng bám, số lượng ảnh đi kèm, v.v.).

## 🚀 Tính năng nổi bật
- **Hiệu năng cao:** Đạt **86.67% Accuracy** và **0.836 ROC AUC** trên tập dữ liệu kiểm thử độc lập.
- **Độ nhạy cân bằng:** Recall nhóm có mảng bám đạt **68.42%** và Precision đạt **86.67%**, tránh bẫy dự đoán lớp đa số.
- **Hệ thống chẩn đoán chi tiết:** Xuất tự động Ma trận nhầm lẫn, Phân tích mức đóng góp thuộc tính (Feature Importance) và Đường cong ROC.

---

## 🛠️ Hướng dẫn cài đặt

### 1. Cài đặt thư viện cần thiết
Đảm bảo bạn đã cài đặt Python 3.8+ và cài các thư viện sau:
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn torch torchvision
```

### 2. Chuẩn bị dữ liệu
Đặt thư mục dữ liệu vào thư mục gốc của dự án theo cấu trúc sau:
```
d:/xlyte/
├── clinical_carotid_dataset_v3/
│   ├── carotid_clinical_dataset_300cases.csv
│   └── CAROTID_IMAGES/
│       └── ... (các ảnh siêu âm IMT động mạch cảnh)
├── dataset.py
├── model.py
├── train.py
├── analyze.py
└── README.md
```

---

## 💻 Cách chạy chương trình

### 1. Huấn luyện mô hình & late fusion
Để chạy vòng lặp huấn luyện đầy đủ cho XGBoost (dữ liệu bảng) và CNN (ảnh siêu âm IMT), sau đó chạy late fusion ensemble:
```bash
python train.py
```

### 2. Xuất báo cáo đánh giá & biểu đồ trực quan
Để chạy đánh giá chi tiết mô hình XGBoost tối ưu và xuất ra các biểu đồ kiểm định (`confusion_matrix.png`, `feature_importance.png`, `roc_curve.png`):
```bash
python analyze.py
```

---

## 📊 Kết quả kiểm thử (XGBoost)
- **Accuracy toàn cục:** 86.67%
- **ROC AUC Score:** 0.8357
- **Thuộc tính đóng góp lớn nhất:**
  1. `IMT_mm` (Độ dày lớp nội trung mạc): 22.61%
  2. `Triglyceride_mg_dL` (Mỡ máu Triglyceride): 13.48%
  3. `Lp(a)_mg_dL` (Lipoprotein a): 12.65%
