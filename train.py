import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm  # Thư viện tạo thanh tiến trình (pip install tqdm)

# --- IMPORT MODULE CỦA BẠN ---
# Giả sử file chứa model tên là sandwich.py và nằm cùng thư mục
from sandwich.sandwich import FloodConvLSTM_UNetHybrid

# ==========================================
# 1. CẤU HÌNH (CONFIG)
# ==========================================
CONFIG = {
    'data_dir': 'processed_data',  # Thư mục chứa file .npy
    'batch_size': 4,               # Giảm xuống nếu bị OOM (Out of Memory)
    'learning_rate': 1e-4,
    'num_epochs': 50,
    'save_dir': 'checkpoints',     # Nơi lưu model
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

# Tạo thư mục lưu model nếu chưa có
if not os.path.exists(CONFIG['save_dir']):
    os.makedirs(CONFIG['save_dir'])

# ==========================================
# 2. DATASET CLASS
# ==========================================
class FloodDataset(Dataset):
    def __init__(self, x_path, y_path):
        print(f"Loading data from {x_path}...")
        # Load data: Giả sử shape từ prep là (N, T, H, W, C) hoặc (N, H, W, C)
        self.X = np.load(x_path).astype(np.float32)
        self.y = np.load(y_path).astype(np.float32)

        # Kiểm tra và xử lý shape cho X (Input)
        # PyTorch ConvLSTM cần: (Batch, Time, Channel, Height, Width)
        # Nếu dữ liệu của bạn đang là (Batch, Time, Height, Width, Channel) -> cần permute
        if self.X.shape[-1] < self.X.shape[-2]: # Check sơ bộ nếu dimension cuối là Channel
            # (N, T, H, W, C) -> (N, T, C, H, W)
            self.X = np.moveaxis(self.X, -1, 2)
        
        # Kiểm tra và xử lý shape cho y (Target)
        # PyTorch Loss cần: (Batch, Channel, Height, Width)
        if len(self.y.shape) == 3: # (N, H, W) -> Thêm kênh C=1 -> (N, 1, H, W)
             self.y = np.expand_dims(self.y, axis=1)
        elif self.y.shape[-1] < self.y.shape[-2]: # (N, H, W, C) -> (N, C, H, W)
             self.y = np.moveaxis(self.y, -1, 1)

        print(f"  -> X shape: {self.X.shape}")
        print(f"  -> y shape: {self.y.shape}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # Chuyển sang Tensor
        x_tensor = torch.from_numpy(self.X[idx])
        y_tensor = torch.from_numpy(self.y[idx])
        return x_tensor, y_tensor

# ==========================================
# 3. TRAINING FUNCTION
# ==========================================
def train_model():
    print(f"--- Running on device: {CONFIG['device']} ---")

    # 1. Load Data
    train_dataset = FloodDataset(
        os.path.join(CONFIG['data_dir'], 'X_train.npy'),
        os.path.join(CONFIG['data_dir'], 'y_train.npy')
    )
    test_dataset = FloodDataset(
        os.path.join(CONFIG['data_dir'], 'X_test.npy'),
        os.path.join(CONFIG['data_dir'], 'y_test.npy')
    )

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

    # 2. Khởi tạo Model
    # Lấy số kênh input tự động từ dataset (Dimension thứ 2 của X: Batch, Time, -> Channel <-, H, W)
    in_channels = train_dataset.X.shape[2] 
    
    print(f"Initializing model with {in_channels} input channels...")
    model = FloodConvLSTM_UNetHybrid(
        in_channels=in_channels,
        hidden_channels=[16, 32, 64], # Có thể tăng lên [32, 64, 128] nếu GPU mạnh
        strides=[1, 2, 2]
    ).to(CONFIG['device'])

    # 3. Loss & Optimizer
    # Nếu output là xác suất (0-1) và dùng 'logits' (chưa qua sigmoid), dùng BCEWithLogitsLoss
    # Nếu output là mực nước (giá trị thực), dùng MSELoss
    criterion = nn.BCEWithLogitsLoss() 
    # criterion = nn.MSELoss() # Dùng cái này nếu train dự báo mực nước (regression)
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])

    # 4. Training Loop
    best_val_loss = float('inf')

    for epoch in range(CONFIG['num_epochs']):
        model.train()
        train_loss = 0.0
        
        # Thanh progress bar cho train
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['num_epochs']} [Train]")
        
        for X_batch, y_batch in loop:
            X_batch = X_batch.to(CONFIG['device'])
            y_batch = y_batch.to(CONFIG['device'])

            # Forward
            outputs = model(X_batch) # Output shape: (B, 1, H, W) logits
            
            # Tính loss
            loss = criterion(outputs, y_batch)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_loader)

        # 5. Validation Loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(CONFIG['device'])
                y_batch = y_batch.to(CONFIG['device'])

                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f} | Val Loss = {avg_val_loss:.4f}")

        # 6. Save Best Model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(CONFIG['save_dir'], 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"--> Saved best model to {save_path}")

    print("Training Complete!")

if __name__ == "__main__":
    train_model()