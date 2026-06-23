import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBClassifier
import lightgbm as lgb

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
        if os.path.exists(img_path):
            image = Image.open(img_path).convert('RGB')
        else:
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        if self.transform:
            image = self.transform(image)
        return image, idx

def extract_features():
    df = pd.read_csv('clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv')
    le = LabelEncoder()
    df['Sex'] = le.fit_transform(df['Sex'])
    num_cols = ['Age', 'Sex', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL', 
                'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL', 'Non_HDL_mg_dL', 'IMT_mm']
    
    scaler = StandardScaler()
    X_tab = scaler.fit_transform(df[num_cols])
    y = df['Plaque_present'].values
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset = IMTDataset(df, 'clinical_carotid_dataset_v3/CAROTID_IMAGES', transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity() # Remove classification head to get 512 embeddings
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()
    
    img_features = []
    with torch.no_grad():
        for imgs, _ in loader:
            feats = model(imgs.to(device))
            img_features.extend(feats.cpu().numpy())
    img_features = np.array(img_features)
    
    X_combined = np.hstack((X_tab, img_features))
    return X_tab, X_combined, y

def train_and_eval():
    X_tab, X_combined, y = extract_features()
    
    X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, random_state=42, stratify=y)
    
    # XGBoost
    xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=0.5, random_state=42)
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)
    xgb_probs = xgb.predict_proba(X_test)[:, 1]
    
    # LightGBM
    lgb_model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, class_weight='balanced', random_state=42)
    lgb_model.fit(X_train, y_train)
    lgb_preds = lgb_model.predict(X_test)
    lgb_probs = lgb_model.predict_proba(X_test)[:, 1]
    
    # Ensemble
    ens_probs = (xgb_probs + lgb_probs) / 2
    ens_preds = (ens_probs > 0.5).astype(int)
    
    print(f"XGBoost Accuracy: {accuracy_score(y_test, xgb_preds):.4f}")
    print(f"LightGBM Accuracy: {accuracy_score(y_test, lgb_preds):.4f}")
    print(f"Ensemble Accuracy: {accuracy_score(y_test, ens_preds):.4f}")
    
    # Try just tabular with XGBoost
    X_train_tab, X_test_tab, _, _ = train_test_split(X_tab, y, test_size=0.2, random_state=42, stratify=y)
    xgb_tab = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, scale_pos_weight=0.5, random_state=42)
    xgb_tab.fit(X_train_tab, y_train)
    print(f"Tabular-Only XGBoost Accuracy: {accuracy_score(y_test, xgb_tab.predict(X_test_tab)):.4f}")

if __name__ == "__main__":
    train_and_eval()
