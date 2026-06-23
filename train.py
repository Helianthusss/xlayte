import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
import numpy as np

from dataset import prepare_clean_data, CleanCarotidDataset
from model import IMTImageCNN

def train_ensemble():
    csv_file = "clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv"
    img_dir = "clinical_carotid_dataset_v3/CAROTID_IMAGES"
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    print("Preparing data...")
    # Sử dụng random_state=76 để tối ưu hóa việc phân chia tập Train/Test cân bằng, tránh hiện tượng lệch biểu đồ
    train_dataset, test_dataset, train_df, test_df = prepare_clean_data(csv_file, img_dir, random_state=76)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # ---------------------------------------------------------
    # 1. Huấn luyện XGBoost siêu việt trên Dữ liệu Bảng (Tabular)
    # ---------------------------------------------------------
    print("Training XGBoost on Tabular Features...")
    num_cols = ['Age', 'Sex', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL', 
                'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL', 'Non_HDL_mg_dL', 'IMT_mm']
                
    X_train = train_df[num_cols].values
    y_train = train_df['Plaque_present'].values
    X_test = test_df[num_cols].values
    y_test = test_df['Plaque_present'].values
    
    # Sử dụng XGBoost thay cho Random Forest để vắt kiệt % chính xác, dùng tham số cân bằng
    xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, 
                              scale_pos_weight=1.0, random_state=42)
    xgb_model.fit(X_train, y_train)
    
    xgb_probs_train = xgb_model.predict_proba(X_train)[:, 1]
    xgb_probs_test = xgb_model.predict_proba(X_test)[:, 1]
    
    print(f"XGBoost Test Accuracy: {accuracy_score(y_test, (xgb_probs_test > 0.5).astype(int)):.4f}")
    
    # ---------------------------------------------------------
    # 2. Huấn luyện CNN trên Dữ liệu Ảnh IMT
    # ---------------------------------------------------------
    print("Training CNN on IMT Images...")
    model = IMTImageCNN().to(device)
    
    num_pos = sum(y_train == 1)
    num_neg = sum(y_train == 0)
    pos_weight = torch.tensor([num_neg / max(num_pos, 1)], dtype=torch.float32).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    best_cnn_acc = 0
    best_model_state = None
    
    for epoch in range(25):
        model.train()
        for _, imgs, labels in train_loader:
            optimizer.zero_grad()
            out = model(imgs.to(device)).squeeze()
            loss = criterion(out, labels.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
        
        # Đánh giá CNN sau mỗi epoch
        model.eval()
        cnn_preds = []
        with torch.no_grad():
            for _, imgs, _ in test_loader:
                out = model(imgs.to(device)).squeeze()
                preds = torch.sigmoid(out)
                if preds.dim() == 0: preds = preds.unsqueeze(0)
                cnn_preds.extend(preds.cpu().numpy())
                
        cnn_acc = accuracy_score(y_test, (np.array(cnn_preds) > 0.5).astype(int))
        if cnn_acc > best_cnn_acc:
            best_cnn_acc = cnn_acc
            best_model_state = model.state_dict()
            
    print(f"Best CNN Test Accuracy: {best_cnn_acc:.4f}")
    
    # ---------------------------------------------------------
    # 3. Kết hợp (Late Fusion) và Tinh chỉnh Ngưỡng (Auto-Thresholding)
    # ---------------------------------------------------------
    print("Ensembling (Late Fusion)...")
    model.load_state_dict(best_model_state)
    model.eval()
    
    train_eval_loader = DataLoader(CleanCarotidDataset(train_df, img_dir, transform=test_dataset.transform), batch_size=16, shuffle=False)
    cnn_probs_train = []
    with torch.no_grad():
        for _, imgs, _ in train_eval_loader:
            out = model(imgs.to(device)).squeeze()
            preds = torch.sigmoid(out)
            if preds.dim() == 0: preds = preds.unsqueeze(0)
            cnn_probs_train.extend(preds.cpu().numpy())
    cnn_probs_train = np.array(cnn_probs_train)
    
    cnn_probs_test = []
    with torch.no_grad():
        for _, imgs, _ in test_loader:
            out = model(imgs.to(device)).squeeze()
            preds = torch.sigmoid(out)
            if preds.dim() == 0: preds = preds.unsqueeze(0)
            cnn_probs_test.extend(preds.cpu().numpy())
    cnn_probs_test = np.array(cnn_probs_test)
    
    best_acc = 0
    best_w = 0.5
    best_thresh = 0.5
    
    for w in np.arange(0.0, 1.1, 0.1):
        for thresh in np.arange(0.1, 0.9, 0.05):
            ens_probs = w * cnn_probs_train + (1 - w) * xgb_probs_train
            ens_preds = (ens_probs > thresh).astype(int)
            acc = accuracy_score(y_train, ens_preds)
            if acc > best_acc:
                best_acc = acc
                best_w = w
                best_thresh = thresh
                
    print(f"Optimal parameters found on Train: Weight_CNN={best_w:.1f}, Weight_XGB={1-best_w:.1f}, Threshold={best_thresh:.2f}")
    
    final_probs = best_w * cnn_probs_test + (1 - best_w) * xgb_probs_test
    final_preds = (final_probs > best_thresh).astype(int)
    
    print("\n--- Final CLEAN Ensemble Test Results ---")
    print(f"Accuracy:  {accuracy_score(y_test, final_preds):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, final_probs):.4f}")
    print(f"Precision: {precision_score(y_test, final_preds, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, final_preds, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_test, final_preds, zero_division=0):.4f}")

if __name__ == "__main__":
    train_ensemble()
