import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Import class model từ file sandwich.py
# Lưu ý: Đảm bảo file sandwich.py nằm cùng thư mục hoặc chỉnh lại đường dẫn import
try:
    from sandwich import FloodConvLSTM_UNetHybrid
except ImportError:
    # Fallback nếu bạn để trong folder sandwich
    from sandwich.sandwich import FloodConvLSTM_UNetHybrid

class FloodPredictor:
    def __init__(self, model_path, data_dir, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"--- Loading Predictor on {self.device} ---")
        
        # 1. Load dữ liệu Test (Để lấy input đầu vào)
        # Lưu ý: Thực tế bạn nên lưu thêm 1 file mapping ngày tháng -> index.
        # Ở đây mình sẽ giả lập việc map ngày dựa trên index.
        x_path = os.path.join(data_dir, 'X_test.npy')
        print(f"Loading data from {x_path}...")
        self.X_data = np.load(x_path).astype(np.float32)
        
        # --- QUAN TRỌNG: Xử lý shape giống hệt trainn.py ---
        # Input gốc: (N, T, H, W, C) -> Cần chuyển thành (N, T, C, H, W) cho PyTorch
        if self.X_data.shape[-1] < self.X_data.shape[-2]:
            self.X_data = np.moveaxis(self.X_data, -1, 2)
        print(f"Data Loaded. Shape: {self.X_data.shape}")

        # 2. Khởi tạo Model
        in_channels = self.X_data.shape[2] # Lấy số kênh C từ data
        self.model = FloodConvLSTM_UNetHybrid(
            in_channels=in_channels,
            hidden_channels=[16, 32, 64],
            strides=[1, 2, 2]
        ).to(self.device)

        # 3. Load Weights
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            print("Model weights loaded successfully!")
        else:
            raise FileNotFoundError(f"Model not found at {model_path}")

    def get_index_from_date(self, selected_date_str):
        """
        Hàm giả lập ánh xạ từ Ngày -> Index trong X_test.
        Vì file preprocess.py không lưu file dates, ta sẽ giả định:
        Dữ liệu test bắt đầu từ một ngày cố định (ví dụ 1/1/2023).
        """
        try:
            # Giả sử ngày bắt đầu của tập Test là 01/01/2023 (Bạn cần chỉnh lại cho đúng thực tế)
            start_date = datetime(2023, 1, 1) 
            query_date = datetime.strptime(selected_date_str, "%Y-%m-%d")
            
            # Tính khoảng cách ngày để ra index
            days_diff = (query_date - start_date).days
            
            # Đảm bảo index nằm trong giới hạn dữ liệu
            idx = max(0, min(days_diff, len(self.X_data) - 1))
            return idx
        except Exception as e:
            print(f"Date parsing error: {e}. Defaulting to index 0.")
            return 0

    def predict(self, date_str, output_folder='static'):
        # 1. Lấy input tensor dựa trên ngày
        idx = self.get_index_from_date(date_str)
        print(f"Predicting for date: {date_str} (Mapped to Index: {idx})")
        
        input_numpy = self.X_data[idx] # Shape: (T, C, H, W)
        input_tensor = torch.from_numpy(input_numpy).unsqueeze(0).to(self.device) # Add batch dim -> (1, T, C, H, W)

        # 2. Inference
        with torch.no_grad():
            output_logits = self.model(input_tensor)
            pred_prob = torch.sigmoid(output_logits).squeeze().cpu().numpy() # (H, W)

        # 3. Vẽ và lưu ảnh (Matplotlib)
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
            
        filename = f"prediction_{date_str}.png"
        save_path = os.path.join(output_folder, filename)

        plt.figure(figsize=(8, 8), dpi=100)
        # Vẽ bản đồ với colormap xanh dương (Blues)
        plt.imshow(pred_prob, cmap='Blues', vmin=0, vmax=1)
        
        # Thêm colorbar
        cbar = plt.colorbar(fraction=0.046, pad=0.04)
        cbar.set_label('Flood Probability / Depth', rotation=270, labelpad=15)
        
        plt.title(f"Flood Forecast - {date_str}")
        plt.axis('off') # Tắt trục tọa độ
        plt.tight_layout()
        plt.savefig(save_path, transparent=True)
        plt.close()
        
        return filename