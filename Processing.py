import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

class ChurnPreprocessing:
    def __init__(self):
        print("--- BẮT ĐẦU PREPROCESSING ---")
 
        self.input_path = 'folder_clean_visual/telco_clean.csv'
        self.output_folder = 'folder_standardized'
        os.makedirs(self.output_folder, exist_ok=True)
        self.df = None

    def load_clean_data(self):
        """Đọc dữ liệu đã làm sạch từ bước EDA"""
        if os.path.exists(self.input_path):
            self.df = pd.read_csv(self.input_path)
            print(f"\n1. Đã đọc dữ liệu: {self.df.shape}")
        else:
            raise FileNotFoundError(f"Không tìm thấy file {self.input_path}. Hãy chạy EDA.py trước!")

    def encode_data(self):
        """Thực hiện Label Encoding và One-Hot Encoding"""
        print("\n2. Mã hóa dữ liệu (Encoding)...")
        
        # 2.1 Label Encoding cho biến mục tiêu (Target) 'Churn'
        # Biến Yes -> 1, No -> 0
        le = LabelEncoder()
        self.df['Churn'] = le.fit_transform(self.df['Churn'])
        print(f"- Đã encode cột 'Churn' (Yes=1, No=0)")
        
        # Lưu lại class label để dùng sau này nếu cần
        joblib.dump(le, os.path.join(self.output_folder, 'label_encoder_churn.pkl'))

        # 2.2 One-Hot Encoding cho các biến phân loại (Categorical)
        # Các cột không phải số (trừ Churn đã xử lý)
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        print(f"- Tìm thấy {len(categorical_cols)} cột cần One-Hot Encoding: {list(categorical_cols)}")
        
        # drop_first=True để tránh đa cộng tuyến (Dummy Variable Trap)
        self.df = pd.get_dummies(self.df, columns=categorical_cols, drop_first=True)
        print(f"- Shape sau khi One-Hot: {self.df.shape}")

    def scale_data(self):
        """Chuẩn hóa dữ liệu số về khoảng [0, 1] dùng Min-Max Scaler"""
        print("\n3. Chuẩn hóa dữ liệu (Scaling)...")
        
        # Các cột số cần chuẩn hóa
        cols_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
        
        scaler = MinMaxScaler()
        
        # Fit và transform dữ liệu
        self.df[cols_to_scale] = scaler.fit_transform(self.df[cols_to_scale])
        
        # Lưu Scaler lại để dùng cho file Predict
        scaler_path = os.path.join(self.output_folder, 'minmax_scaler.pkl')
        joblib.dump(scaler, scaler_path)
        print(f"- Đã chuẩn hóa Min-Max cho: {cols_to_scale}")
        print(f"- Đã lưu file scaler tại: {scaler_path}")

    def split_and_save(self):
        """Chia tập Train/Test và lưu file"""
        print("\n4. Chia tập Train/Test và Lưu file...")
        
        X = self.df.drop('Churn', axis=1)
        y = self.df['Churn']
        
        # Chia tỉ lệ 80% Train - 20% Test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Lưu các file vào folder 2
        X_train.to_csv(os.path.join(self.output_folder, 'X_train.csv'), index=False)
        X_test.to_csv(os.path.join(self.output_folder, 'X_test.csv'), index=False)
        y_train.to_csv(os.path.join(self.output_folder, 'y_train.csv'), index=False)
        y_test.to_csv(os.path.join(self.output_folder, 'y_test.csv'), index=False)
        
        print(f"-> Đã lưu 4 file (X_train, X_test, y_train, y_test) vào '{self.output_folder}'")
        print(f"-> Kích thước tập Train: {X_train.shape}")
        print(f"-> Kích thước tập Test: {X_test.shape}")

    def run(self):
        self.load_clean_data()
        self.encode_data()
        self.scale_data()
        self.split_and_save()
        print("\n--- HOÀN THÀNH PREPROCESSING ---")

if __name__ == "__main__":
    preprocessor = ChurnPreprocessing()
    preprocessor.run()