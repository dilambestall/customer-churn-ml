import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Cấu hình
model_name = "RandomForest"
input_folder = 'folder_standardized'
output_folder = 'models_and_results'
os.makedirs(output_folder, exist_ok=True)

print(f"--- TRAINING MODEL 2: {model_name} ---")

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
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 3. Evaluate
print("3. Đánh giá mô hình...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"   -> Độ chính xác (Accuracy): {acc:.4f}")
print("\nBáo cáo chi tiết:")
print(classification_report(y_test, y_pred))

# 4. Visualize Feature Importance
importances = model.feature_importances_
feature_names = X_train.columns
feature_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_imp_df = feature_imp_df.sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', hue='Feature', data=feature_imp_df, palette='viridis', legend=False)

plt.title(f'Top 10 Yếu tố quan trọng nhất - {model_name}')
plt.xlabel('Mức độ ảnh hưởng')

# Lưu biểu đồ
img_path = os.path.join(output_folder, f'{model_name}_feature_importance.png')
plt.savefig(img_path)
print(f"   -> Đã lưu biểu đồ Feature Importance tại: {img_path}")
plt.close()

# 5. Save Model
model_path = os.path.join(output_folder, f'{model_name}.pkl')
joblib.dump(model, model_path)
print(f"   -> Đã lưu model tại: {model_path}")
print("--- HOÀN THÀNH ---")