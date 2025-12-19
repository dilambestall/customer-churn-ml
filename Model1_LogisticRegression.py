import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# Cấu hình
model_name = "LogisticRegression"
input_folder = 'folder_standardized'
output_folder = 'models_and_results'
os.makedirs(output_folder, exist_ok=True)

print(f"--- TRAINING MODEL 1: {model_name} ---")

# 1. Load Data
print("1. Đang đọc dữ liệu...")
try:
    X_train = pd.read_csv(os.path.join(input_folder, 'X_train.csv'))
    y_train = pd.read_csv(os.path.join(input_folder, 'y_train.csv')).values.ravel()
    X_test = pd.read_csv(os.path.join(input_folder, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(input_folder, 'y_test.csv')).values.ravel()
except FileNotFoundError:
    print("Lỗi: Không tìm thấy dữ liệu trong folder. Hãy chạy Preprocessing.py trước.")
    exit()


# 2. Train Model
print(f"2. Đang huấn luyện {model_name}...")
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

# 3. Evaluate
print("3. Đánh giá mô hình...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"   -> Độ chính xác (Accuracy): {acc:.4f}")
print("\nBáo cáo chi tiết (Classification Report):")
print(classification_report(y_test, y_pred))

# 4. Visualize Confusion Matrix (Quan trọng cho Slide)
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Churn', 'Yes Churn'], yticklabels=['No Churn', 'Yes Churn'])
plt.title(f'Confusion Matrix - {model_name}\nAccuracy: {acc:.2%}')
plt.ylabel('Thực tế (Actual)')
plt.xlabel('Dự đoán (Predicted)')

# Lưu biểu đồ
img_path = os.path.join(output_folder, f'{model_name}_confusion_matrix.png')
plt.savefig(img_path)
print(f"   -> Đã lưu biểu đồ Confusion Matrix tại: {img_path}")
plt.close()

# 5. Save Model
model_path = os.path.join(output_folder, f'{model_name}.pkl')
joblib.dump(model, model_path)
print(f"   -> Đã lưu model tại: {model_path}")
print("--- HOÀN THÀNH ---")