import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Cấu hình hiển thị
sns.set_theme(style="whitegrid") # Cập nhật cú pháp set theme mới
plt.rcParams['figure.figsize'] = (10, 6)

class ChurnEDA:
    def __init__(self, file_path):
        print("--- KHỞI TẠO EDA---")
        self.file_path = file_path
        self.df = None
        
        # Định nghĩa tên folder
        self.folder_1 = 'D:\PROJECT\PYTHON\Machine_Learning\Project_Cuoi_Ki\folder_clean_visual'
        self.folder_2 = 'D:\PROJECT\PYTHON\Machine_Learning\Project_Cuoi_Ki\folder_standardized'
        
        # Tạo folder
        os.makedirs(self.folder_1, exist_ok=True)
        os.makedirs(self.folder_2, exist_ok=True)
        print(f"Đã kiểm tra thư mục: {self.folder_1}, {self.folder_2}")

    def load_data(self):
        """Đọc dữ liệu và hiển thị thông tin cơ bản"""
        print("\n1. LOAD DATA")
        try:
            self.df = pd.read_csv(self.file_path)
            print(f"Đọc file thành công. Shape: {self.df.shape}")
        except Exception as e:
            print(f"Lỗi đọc file: {e}")
            exit() # Dừng chương trình nếu không đọc được file

    def clean_data(self):
        """Xử lý dữ liệu thô"""
        print("\n2. CLEAN DATA")
        
        # 1. Xóa cột customerID
        if 'customerID' in self.df.columns:
            self.df.drop('customerID', axis=1, inplace=True)
            print("- Đã xóa cột 'customerID'")

        # 2. Xử lý cột 'TotalCharges'
        self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce')
        
        # Xử lý NaN
        missing_val = self.df.isnull().sum().sum()
        if missing_val > 0:
            self.df.dropna(inplace=True) 
            print(f"- Đã xóa {missing_val} dòng chứa giá trị thiếu (NaN)")

        # Lưu file sạch
        clean_path = os.path.join(self.folder_1, 'telco_clean.csv')
        self.df.to_csv(clean_path, index=False)
        print(f"-> Đã lưu dữ liệu sạch tại: {clean_path}")

    def visualize_data(self):
        print("\n3. VISUALIZATION")
        
        # 3.1 Biểu đồ Target
        plt.figure()
        
        ax = sns.countplot(x='Churn', hue='Churn', data=self.df, palette='viridis', legend=False)
        plt.title('Phân phối khách hàng rời bỏ (Churn Distribution)')
        
        # Dùng container để gán nhãn số lượng
        for container in ax.containers:
            ax.bar_label(container)
            
        save_path = os.path.join(self.folder_1, '1_target_distribution.png')
        plt.savefig(save_path)
        plt.close()
        print("- Đã lưu biểu đồ 1")

        # 3.2 Biểu đồ Internet Service
        plt.figure()
        ax = sns.countplot(x='InternetService', hue='Churn', data=self.df, palette='Set2')
        plt.title('Tỷ lệ rời bỏ theo loại dịch vụ Internet')
        
        # Gán nhãn số liệu
        for container in ax.containers:
            ax.bar_label(container)
            
        save_path = os.path.join(self.folder_1, '2_internet_service_churn.png')
        plt.savefig(save_path)
        plt.close()
        print("- Đã lưu biểu đồ 2")

        # 3.3 Biểu đồ MonthlyCharges
        plt.figure()
     
        sns.kdeplot(data=self.df, x='MonthlyCharges', hue='Churn', 
                    fill=True, common_norm=False, palette=['blue', 'red'], alpha=0.5)
        plt.title('Phân phối cước phí tháng (Monthly Charges Distribution)')
        
        save_path = os.path.join(self.folder_1, '3_monthly_charges_kde.png')
        plt.savefig(save_path)
        plt.close()
        print("- Đã lưu biểu đồ 3")

        # 3.4 Correlation Matrix
        plt.figure(figsize=(10, 8))
        numeric_df = self.df.select_dtypes(include=[np.number])
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title('Ma trận tương quan các biến số')
        
        save_path = os.path.join(self.folder_1, '4_correlation_matrix.png')
        plt.savefig(save_path)
        plt.close()
        print("- Đã lưu biểu đồ 4")

    def run(self):
        self.load_data()
        self.clean_data()
        self.visualize_data()
        print("\n--- HOÀN THÀNH EDA ---")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    dataset_path = r'D:\PROJECT\PYTHON\ml\Project_Cuoi_Ki\data\WA_Fn-UseC_-Telco-Customer-Churn.csv'
    
    if os.path.exists(dataset_path):
        eda = ChurnEDA(dataset_path)
        eda.run()
    else:
        print(f"Lỗi: Không tìm thấy file tại {dataset_path}")