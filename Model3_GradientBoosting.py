import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# Cấu hình
model_name = "GradientBoosting"
input_folder = 'folder_standardized'
output_folder = 'models_and_results'
os.makedirs(output_folder, exist_ok=True)

print(f"--- TRAINING MODEL 3: {model_name} ---")

# 1. Load Data
print("1. Đang đọc dữ liệu...")
try:
    X_train = pd.read_csv(os.path.join(input_folder, 'X_train.csv'))
    y_train = pd.read_csv(os.path.join(input_folder, 'y_train.csv')).values.ravel()
    X_test = pd.read_csv(os.path.join(input_folder, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(input_folder, 'y_test.csv')).values.ravel()
except FileNotFoundError:
    print("Lỗi: Không tìm thấy dữ liệu. Hãy chạy Preprocessing.py trước.")
    exit()

# 2. Train Model
print(f"2. Đang huấn luyện {model_name}...")
# learning_rate=0.1: Tốc độ học (càng nhỏ càng kỹ nhưng lâu)
model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
model.fit(X_train, y_train)

# 3. Evaluate
print("3. Đánh giá mô hình...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"   -> Độ chính xác (Accuracy): {acc:.4f}")
print("\nBáo cáo chi tiết:")
print(classification_report(y_test, y_pred))

# 4. Visualize Confusion Matrix
# Vẽ ma trận nhầm lẫn để so sánh với 2 model kia
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=['No Churn', 'Yes Churn'], yticklabels=['No Churn', 'Yes Churn'])
plt.title(f'Confusion Matrix - {model_name}\nAccuracy: {acc:.2%}')
plt.ylabel('Thực tế')
plt.xlabel('Dự đoán')

# Lưu biểu đồ
img_path = os.path.join(output_folder, f'{model_name}_confusion_matrix.png')
plt.savefig(img_path)
print(f"   -> Đã lưu biểu đồ tại: {img_path}")
plt.close()

# 5. Save Model
model_path = os.path.join(output_folder, f'{model_name}.pkl')
joblib.dump(model, model_path)
print(f"   -> Đã lưu model tại: {model_path}")
print("--- HOÀN THÀNH ---")