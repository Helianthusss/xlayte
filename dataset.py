import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

class CleanCarotidDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        
    def __len__(self):
        return len(self.dataframe)
        
    def __getitem__(self, idx):
        # 9 Tabular features (Sạch, không có data leakage)
        tabular_features = self.dataframe.iloc[idx][['Age', 'Sex', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 
                                                     'LDL_C_mg_dL', 'Triglyceride_mg_dL', 
                                                     'Total_Cholesterol_mg_dL', 'Non_HDL_mg_dL', 'IMT_mm']].values.astype('float32')
        
        patient_id = self.dataframe.iloc[idx]['Patient_ID']
        
        # CHỈ nạp ảnh IMT chung cho tất cả bệnh nhân để tránh rò rỉ (leakage) số lượng ảnh
        img_path = os.path.join(self.img_dir, f"{patient_id}_IMT.png")
        if os.path.exists(img_path):
            image = Image.open(img_path).convert('RGB')
        else:
            image = Image.new('RGB', (224, 224), (0, 0, 0))
            
        if self.transform:
            image = self.transform(image)
            
        label = self.dataframe.iloc[idx]['Plaque_present']
        return torch.tensor(tabular_features), image, torch.tensor(label, dtype=torch.float32)

def prepare_clean_data(csv_file, img_dir, test_size=0.2, random_state=42):
    df = pd.read_csv(csv_file)
    
    # Mã hóa giới tính
    le = LabelEncoder()
    df['Sex'] = le.fit_transform(df['Sex']) # Nam/Nữ -> 0/1
    
    # Chuẩn hóa dữ liệu số
    num_cols = ['Age', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL', 
                'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL', 'Non_HDL_mg_dL', 'IMT_mm']
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    # Phân chia dữ liệu (Train/Test) - Stratify để cân bằng nhãn
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df['Plaque_present'])
    
    # Augmentation cực mạnh cho ảnh để tránh overfitting trên tập nhỏ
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
    
    train_dataset = CleanCarotidDataset(train_df, img_dir, transform=transform_train)
    test_dataset = CleanCarotidDataset(test_df, img_dir, transform=transform_test)
    
    return train_dataset, test_dataset, train_df, test_df
