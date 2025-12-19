import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, roc_curve, auc
import joblib
import os
import sys

# --- CẤU HÌNH ---
base_path = r"D:\PROJECT\PYTHON\ml\Project_Cuoi_Ki"
input_folder = os.path.join(base_path, 'folder_standardized')
models_folder = os.path.join(base_path, 'models_and_results')
output_folder = models_and_results = os.path.join(base_path, 'models_and_results')

print("--- SO SÁNH CÁC MODEL (COMPARISON) ---")

# 1. Load Data
try:
    X_test = pd.read_csv(os.path.join(input_folder, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(input_folder, 'y_test.csv')).values.ravel()
except FileNotFoundError:
    print("Lỗi: Không tìm thấy dữ liệu Test.")
    sys.exit()

# 2. Load 3 Models
model_names = ['LogisticRegression', 'RandomForest', 'GradientBoosting']
models = {}
try:
    for name in model_names:
        models[name] = joblib.load(os.path.join(models_folder, f'{name}.pkl'))
    print("Đã load xong 3 models.")
except FileNotFoundError:
    print("Lỗi: Chưa train đủ 3 models. Hãy chạy các file training trước.")
    sys.exit()

# --- VẼ BIỂU ĐỒ 1: SO SÁNH ACCURACY & F1-SCORE ---
print("1. Đang vẽ biểu đồ so sánh chỉ số...")
results = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results.append({'Model': name, 'Metric': 'Accuracy', 'Score': acc})
    results.append({'Model': name, 'Metric': 'F1-Score', 'Score': f1})

df_res = pd.DataFrame(results)

plt.figure(figsize=(10, 6))
# Vẽ biểu đồ cột nhóm (Grouped Bar Chart)
ax = sns.barplot(x='Model', y='Score', hue='Metric', data=df_res, palette='muted')
plt.title('So sánh Hiệu quả giữa các Model', fontsize=14)
plt.ylim(0, 1.0) # Set trục Y từ 0 đến 1

# Hiện số trên cột
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', padding=3)

save_path_1 = os.path.join(output_folder, 'Final_Model_Comparison_Bar.png')
plt.savefig(save_path_1)
print(f"-> Đã lưu: {save_path_1}")
plt.close()

# --- VẼ BIỂU ĐỒ 2: ROC CURVE (ĐƯỜNG CONG ROC) ---
print("2. Đang vẽ biểu đồ ROC Curve...")
plt.figure(figsize=(8, 6))

for name, model in models.items():
    # Lấy xác suất dự đoán (Probability) cho class 1 (Churn)
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    # Vẽ đường cong
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')

# Vẽ đường chéo ngẫu nhiên (Baseline)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (Báo động giả)')
plt.ylabel('True Positive Rate (Dự đoán đúng)')
plt.title('So sánh ROC Curve (Diện tích dưới đường cong)', fontsize=14)
plt.legend(loc="lower right")

save_path_2 = os.path.join(output_folder, 'Final_ROC_Curve.png')
plt.savefig(save_path_2)
print(f"-> Đã lưu: {save_path_2}")
plt.close()

print("\n--- HOÀN THÀNH TẤT CẢ ---")
print("Hãy dùng 2 ảnh trong folder models_and_results để đưa vào Slide.")





# --- VẼ BIỂU ĐỒ 3 (OPTIONAL): PHÂN PHỐI XÁC SUẤT DỰ ĐOÁN ---
# (Thêm đoạn này vào cuối file Model_Comparison.py nếu muốn)
print("3. Đang vẽ biểu đồ Phân phối Xác suất (Risk Distribution)...")
plt.figure(figsize=(10, 6))

# Lấy xác suất Churn của model tốt nhất (Gradient Boosting)
best_model = models['GradientBoosting']
y_prob_best = best_model.predict_proba(X_test)[:, 1]

# Vẽ Histogram
sns.histplot(data=y_prob_best, bins=20, kde=True, color='purple')
plt.title('Phân phối Độ rủi ro (Risk Probability Distribution) - Gradient Boosting')
plt.xlabel('Xác suất rời bỏ (0=An toàn, 1=Rủi ro cao)')
plt.ylabel('Số lượng khách hàng')
plt.axvline(0.5, color='red', linestyle='--', label='Ngưỡng quyết định (0.5)')
plt.legend()

save_path_3 = os.path.join(output_folder, 'Final_Risk_Distribution.png')
plt.savefig(save_path_3)
print(f"   -> Đã lưu: {save_path_3}")
plt.close()