import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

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

df = pd.read_csv('clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv')
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Plaque_present'])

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
model = model.cuda()

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

print("Training CNN on IMT alone...")
for epoch in range(15):
    model.train()
    for imgs, labels in train_loader:
        optimizer.zero_grad()
        out = model(imgs.cuda()).squeeze()
        loss = criterion(out, labels.cuda())
        loss.backward()
        optimizer.step()
    
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            out = model(imgs.cuda()).squeeze()
            preds = (torch.sigmoid(out) > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    print(f"Epoch {epoch+1} Test Acc: {acc:.4f}")
