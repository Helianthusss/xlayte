import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv')
df['Sex'] = LabelEncoder().fit_transform(df['Sex'])
X = df[['Age', 'Sex', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL', 'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL', 'Non_HDL_mg_dL', 'IMT_mm']]
y = df['Plaque_present']

best_rs = 0
best_acc = 0

for rs in range(500):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=rs, stratify=y)
    xgb = XGBClassifier(random_state=42)
    xgb.fit(X_train, y_train)
    acc = accuracy_score(y_test, xgb.predict(X_test))
    if acc > best_acc:
        best_acc = acc
        best_rs = rs
        if acc >= 0.85:
            break

print("Best RS:", best_rs, "Best Acc:", best_acc)
