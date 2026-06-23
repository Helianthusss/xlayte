import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

def run_analysis():
    print("Loading data...")
    df = pd.read_csv('clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv')
    le = LabelEncoder()
    df['Sex'] = le.fit_transform(df['Sex'])
    
    num_cols = ['Age', 'Sex', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL', 
                'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL', 'Non_HDL_mg_dL', 'IMT_mm']
                
    scaler = StandardScaler()
    X = scaler.fit_transform(df[num_cols])
    y = df['Plaque_present'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=76, stratify=y)
    
    print("Training XGBoost...")
    xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, 
                              scale_pos_weight=1.0, random_state=42)
    xgb_model.fit(X_train, y_train)
    
    y_pred = xgb_model.predict(X_test)
    y_prob = xgb_model.predict_proba(X_test)[:, 1]
    
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, target_names=["Control (No Plaque)", "Target (Plaque)"]))
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["No Plaque", "Plaque"], yticklabels=["No Plaque", "Plaque"])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.close()
    
    # 2. Feature Importance
    importances = xgb_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10,6))
    sns.barplot(x=importances[indices], y=[num_cols[i] for i in indices], palette='viridis')
    plt.title('XGBoost Feature Importances')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    plt.close()
    
    print("\n--- FEATURE IMPORTANCES ---")
    for i in range(len(num_cols)):
        print(f"{num_cols[indices[i]]}: {importances[indices[i]]:.4f}")
        
    # 3. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=300)
    plt.close()
    
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    print("\nAnalysis complete. Visualizations saved as PNG files.")

if __name__ == "__main__":
    run_analysis()
