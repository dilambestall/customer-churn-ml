import pandas as pd
import numpy as np
import joblib
import os
import sys

class ChurnPredictor:
    def __init__(self):
        print("--- KHỞI TẠO HỆ THỐNG DỰ ĐOÁN (3 MODELS) ---")
        
        # Cấu hình đường dẫn tuyệt đối
        base_path = r"D:\PROJECT\PYTHON\ml\Project_Cuoi_Ki"
        self.models_folder = os.path.join(base_path, 'models_and_results')
        self.data_folder = os.path.join(base_path, 'folder_standardized')
        
        # 1. Load các thành phần đã lưu
        try:
            # Load Scaler
            self.scaler = joblib.load(os.path.join(self.data_folder, 'minmax_scaler.pkl'))
            
            # Load cấu trúc cột của tập Train
            self.train_columns = pd.read_csv(os.path.join(self.data_folder, 'X_train.csv'), nrows=0).columns
            
            # Load 3 Model
            print("Đang load các model...")
            self.model_lr = joblib.load(os.path.join(self.models_folder, 'LogisticRegression.pkl'))
            self.model_rf = joblib.load(os.path.join(self.models_folder, 'RandomForest.pkl'))
            self.model_gb = joblib.load(os.path.join(self.models_folder, 'GradientBoosting.pkl'))
            
            print("-> Đã load xong: Scaler, Cấu trúc cột, và 3 Model.")
            
        except FileNotFoundError as e:
            print(f"Lỗi thiếu file: {e}")
            print("Vui lòng kiểm tra lại đường dẫn hoặc chạy các file Training trước.")
            sys.exit()

    def preprocess_new_input(self, input_dict):
        """
        Biến đổi dữ liệu nhập tay thành format y hệt dữ liệu Train
        """
        # B1: Chuyển dict thành DataFrame
        df_new = pd.DataFrame([input_dict])
        
        # B2: Xử lý TotalCharges
        df_new['TotalCharges'] = pd.to_numeric(df_new['TotalCharges'], errors='coerce').fillna(0)
        
        # B3: One-Hot Encoding
        df_new = pd.get_dummies(df_new)
        
        # B4: Align Columns (Bắt buộc khớp với tập train)
        df_new = df_new.reindex(columns=self.train_columns, fill_value=0)
        
        # B5: Scaling
        cols_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
        df_new[cols_to_scale] = self.scaler.transform(df_new[cols_to_scale])
        
        return df_new

    def predict(self, input_data):
        """Thực hiện dự đoán và so sánh 3 model"""
        processed_data = self.preprocess_new_input(input_data)
        
        print("\n" + "="*60)
        print(" KẾT QUẢ DỰ ĐOÁN KHÁCH HÀNG")
        print("="*60)
        print(f"Khách hàng: {input_data['Contract']} | Net: {input_data['InternetService']} | Cước: ${input_data['MonthlyCharges']}")
        print("-" * 60)
        print(f"{'MODEL NAME':<25} | {'DỰ ĐOÁN':<15} | {'TỈ LỆ RỦI RO':<15}")
        print("-" * 60)

        # 1. Logistic Regression
        pred_lr = self.model_lr.predict(processed_data)[0]
        prob_lr = self.model_lr.predict_proba(processed_data)[0][1]
        res_lr = "RỜI BỎ" if pred_lr == 1 else "Ở Lại"
        print(f"{'1. Logistic Regression':<25} | {res_lr:<15} | {prob_lr:.2%}")

        # 2. Random Forest
        pred_rf = self.model_rf.predict(processed_data)[0]
        prob_rf = self.model_rf.predict_proba(processed_data)[0][1]
        res_rf = "RỜI BỎ" if pred_rf == 1 else "Ở Lại"
        print(f"{'2. Random Forest':<25} | {res_rf:<15} | {prob_rf:.2%}")

        # 3. Gradient Boosting
        pred_gb = self.model_gb.predict(processed_data)[0]
        prob_gb = self.model_gb.predict_proba(processed_data)[0][1]
        res_gb = "RỜI BỎ" if pred_gb == 1 else "Ở Lại"
        print(f"{'3. Gradient Boosting':<25} | {res_gb:<15} | {prob_gb:.2%}")
        
        print("="*60 + "\n")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    predictor = ChurnPredictor()
    
    # --- Case 1: Khách hàng rủi ro cao ---
    case_risk = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 1,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 85.0,
        'TotalCharges': 85.0
    }

    # --- Case 2: Khách hàng an toàn ---
    case_safe = {
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'Yes',
        'tenure': 48,
        'PhoneService': 'Yes',
        'MultipleLines': 'Yes',
        'InternetService': 'DSL',
        'OnlineSecurity': 'Yes',
        'OnlineBackup': 'Yes',
        'DeviceProtection': 'Yes',
        'TechSupport': 'Yes',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes',
        'Contract': 'Two year',
        'PaperlessBilling': 'No',
        'PaymentMethod': 'Bank transfer (automatic)',
        'MonthlyCharges': 60.0,
        'TotalCharges': 3000.0
    }

    predictor.predict(case_risk)
    predictor.predict(case_safe)