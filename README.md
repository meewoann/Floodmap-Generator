# 🌊 Flood Forecasting System using ConvLSTM & U-Net

Hệ thống dự báo ngập lụt dựa trên dữ liệu chuỗi thời gian (Satellite Time-series) sử dụng kiến trúc Deep Learning lai ghép giữa **ConvLSTM** và **U-Net**. Dự án bao gồm trọn bộ quy trình từ xử lý ảnh vệ tinh, huấn luyện mô hình đến giao diện Web App để trực quan hóa kết quả.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## 🚀 Tính năng chính

* **Spatio-Temporal Analysis:** Xử lý dữ liệu không gian & thời gian từ ảnh vệ tinh đa quang phổ.
* **Hybrid Deep Learning Model:**
    * **ConvLSTM Encoder:** Nắm bắt đặc trưng thay đổi theo thời gian (temporal dependencies).
    * **U-Net Decoder:** Sử dụng Skip Connections để khôi phục chi tiết không gian (spatial reconstruction) cho bản đồ ngập lụt.
* **Feature Engineering:** Tự động tạo đặc trưng chu kỳ (Cyclical features: Sin/Cos) cho ngày tháng để model hiểu tính chất mùa vụ.
* **Web Interface:** Giao diện trực quan cho phép người dùng chọn ngày và xem bản đồ dự báo ngay lập tức.

## 📂 Cấu trúc dự án

```text
├── dataset/                  # Chứa ảnh vệ tinh gốc (.tif)
├── processed_data/           # Dữ liệu sau khi tiền xử lý (.npy)
├── checkpoints/              # Nơi lưu model (best_model.pth)
├── static/                   # CSS và ảnh kết quả dự báo
│   └── style.css
├── templates/                # Giao diện HTML
│   └── index.html
├── sandwich/                 # Module kiến trúc Model
│   └── sandwich.py           # Định nghĩa ConvLSTMCell, UNetDecoder
├── preprocessing/            # Module xử lý dữ liệu
│   └── prep.py               # Các hàm clean, windowing, normalize
├── preprocess.py             # Script chạy chuẩn bị dữ liệu
├── train.py                  # Script huấn luyện mô hình
├── predictor.py              # Class dự báo (Inference logic)
├── app.py                    # Flask App (Main entry point)
└── README.md

🛠️ Cài đặt
Clone repository:

Bash

git clone [https://github.com/your-username/flood-prediction.git](https://github.com/your-username/flood-prediction.git)
cd flood-prediction
Cài đặt các thư viện cần thiết:

Bash

pip install torch torchvision numpy matplotlib flask rasterio tqdm pillow
⚙️ Hướng dẫn sử dụng
Bước 1: Tiền xử lý dữ liệu (Preprocessing)
Đặt các file ảnh vệ tinh (.tif) vào thư mục dataset/. Sau đó chạy lệnh:

Bash

python preprocess.py
Script sẽ làm sạch tên file, resize ảnh về 256x256, tạo sliding windows (size=12) và lưu thành các file .npy vào thư mục processed_data/.

Bước 2: Huấn luyện mô hình (Training)
Sau khi có dữ liệu, tiến hành train model:

Bash

python train.py
Quá trình train sẽ tự động lưu model tốt nhất vào checkpoints/best_model.pth dựa trên Validation Loss.

Bước 3: Khởi chạy Web App
Mở ứng dụng web để xem dự báo:

Bash

python app.py
Truy cập trình duyệt tại: http://127.0.0.1:5000

Nhập ngày muốn dự báo và nhấn Dự đoán. Kết quả là bản đồ xác suất ngập lụt.

🧠 Kiến trúc Mô hình (Technical Details)
Mô hình FloodConvLSTM_UNetHybrid được thiết kế để xử lý đầu vào dạng chuỗi video (Batch, Time, Channels, Height, Width):

Encoder (ConvLSTM): Gồm 3 lớp ConvLSTM với strides=[1, 2, 2]. Lớp này giúp giảm kích thước không gian đồng thời lưu giữ thông tin chuỗi thời gian vào các hidden states.

Bottleneck: Output của timestep cuối cùng từ lớp ConvLSTM sâu nhất.

Decoder (U-Net): Sử dụng các lớp Transpose Convolution để upsample. Đặc biệt, Skip Connections được sử dụng để nối (concatenate) hidden states từ các lớp Encoder sang Decoder tương ứng, giúp khôi phục chi tiết biên của vùng ngập.