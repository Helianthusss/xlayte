# Carotid Plaque Presence Prediction

## 🛠️ Cài đặt thư viện
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn torch torchvision
```

## 💻 Lệnh chạy chương trình

1. Huấn luyện mô hình (XGBoost + CNN):
```bash
python train.py
```

2. Phân tích kết quả & Xuất biểu đồ chẩn đoán (`confusion_matrix.png`, `feature_importance.png`, `roc_curve.png`):
```bash
python analyze.py
```
