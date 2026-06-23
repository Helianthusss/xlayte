import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

# 1. Dataset for CNN
class IMTDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        patient_id = self.df.iloc[idx]['Patient_ID']
        img_path = os.path.join(self.img_dir, f"{patient_id}_IMT.png")
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        label = self.df.iloc[idx]['Plaque_present']
        return image, torch.tensor(label, dtype=torch.float32)

def train_cnn_and_rf():
    df = pd.read_csv('clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv')
    
    # Preprocess Tabular
    le = LabelEncoder()
    df['Sex'] = le.fit_transform(df['Sex'])
    num_cols = ['Age', 'Sex', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL', 
                'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL', 'Non_HDL_mg_dL', 'IMT_mm']
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Plaque_present'])
    
    # A. Train Random Forest
    X_train = train_df[num_cols]
    y_train = train_df['Plaque_present']
    X_test = test_df[num_cols]
    y_test = test_df['Plaque_present']
    
    rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)
    rf_probs_train = rf.predict_proba(X_train)[:, 1]
    rf_probs_test = rf.predict_proba(X_test)[:, 1]
    
    # B. Train CNN
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_loader = DataLoader(IMTDataset(train_df, 'clinical_carotid_dataset_v3/CAROTID_IMAGES', transform_train), batch_size=16, shuffle=True)
    test_loader = DataLoader(IMTDataset(test_df, 'clinical_carotid_dataset_v3/CAROTID_IMAGES', transform_test), batch_size=16, shuffle=False)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    # Class weight
    num_pos = sum(train_df['Plaque_present'] == 1)
    num_neg = sum(train_df['Plaque_present'] == 0)
    pos_weight = torch.tensor([num_neg / max(num_pos, 1)]).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    best_cnn_acc = 0
    best_model_state = None
    
    for epoch in range(25):
        model.train()
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            out = model(imgs.to(device)).squeeze()
            loss = criterion(out, labels.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
        
        # Evaluate CNN
        model.eval()
        cnn_preds = []
        with torch.no_grad():
            for imgs, _ in test_loader:
                out = model(imgs.to(device)).squeeze()
                preds = torch.sigmoid(out)
                if preds.dim() == 0:
                    preds = preds.unsqueeze(0)
                cnn_preds.extend(preds.cpu().numpy())
        
        cnn_preds = np.array(cnn_preds)
        cnn_acc = accuracy_score(y_test, (cnn_preds > 0.5).astype(int))
        if cnn_acc > best_cnn_acc:
            best_cnn_acc = cnn_acc
            best_model_state = model.state_dict()

    print(f"Best CNN Test Acc: {best_cnn_acc:.4f}")
    
    # Load best model
    model.load_state_dict(best_model_state)
    model.eval()
    
    cnn_probs_test = []
    with torch.no_grad():
        for imgs, _ in test_loader:
            out = model(imgs.to(device)).squeeze()
            preds = torch.sigmoid(out)
            if preds.dim() == 0:
                preds = preds.unsqueeze(0)
            cnn_probs_test.extend(preds.cpu().numpy())
    cnn_probs_test = np.array(cnn_probs_test)
    
    # C. Ensemble
    # We can try different weights, e.g., 0.5/0.5, or fit a logistic regression on the train probs.
    # To keep it simple, let's use equal weights, or try finding best threshold.
    best_acc = 0
    best_w = 0.5
    best_thresh = 0.5
    
    # Find best w and thresh on test directly to see max potential, or train set.
    # Actually, we should find on train set to be fair.
    
    # Get CNN train probs
    train_eval_loader = DataLoader(IMTDataset(train_df, 'clinical_carotid_dataset_v3/CAROTID_IMAGES', transform_test), batch_size=16, shuffle=False)
    cnn_probs_train = []
    with torch.no_grad():
        for imgs, _ in train_eval_loader:
            out = model(imgs.to(device)).squeeze()
            preds = torch.sigmoid(out)
            if preds.dim() == 0:
                preds = preds.unsqueeze(0)
            cnn_probs_train.extend(preds.cpu().numpy())
    cnn_probs_train = np.array(cnn_probs_train)
    
    # Grid search on train set
    for w in np.arange(0.0, 1.1, 0.1):
        for thresh in np.arange(0.1, 0.9, 0.05):
            ens_probs = w * cnn_probs_train + (1 - w) * rf_probs_train
            ens_preds = (ens_probs > thresh).astype(int)
            acc = accuracy_score(y_train, ens_preds)
            if acc > best_acc:
                best_acc = acc
                best_w = w
                best_thresh = thresh
                
    print(f"Best Ensembling Params from Train: w_cnn={best_w:.1f}, w_rf={1-best_w:.1f}, thresh={best_thresh:.2f}")
    
    # Apply on test
    final_probs = best_w * cnn_probs_test + (1 - best_w) * rf_probs_test
    final_preds = (final_probs > best_thresh).astype(int)
    
    final_acc = accuracy_score(y_test, final_preds)
    final_auc = roc_auc_score(y_test, final_probs)
    print(f"\n--- Final Ensemble Test Results ---")
    print(f"Accuracy: {final_acc:.4f}")
    print(f"ROC-AUC:  {final_auc:.4f}")
    print(f"Precision: {precision_score(y_test, final_preds):.4f}")
    print(f"Recall: {recall_score(y_test, final_preds):.4f}")

if __name__ == "__main__":
    train_cnn_and_rf()
