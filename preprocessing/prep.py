import os
import rasterio
import numpy as np
from PIL import Image
from datetime import datetime

# --- 1. Hàm làm sạch tên file ---
def clean_file_names(file_list):
    cleaned_files = []
    for file in file_list:
        cleaned_file = file.replace("_ ", "_") 
        cleaned_files.append(cleaned_file)
    return cleaned_files

# --- 2. Hàm trích xuất ngày tháng ---
def extract_dates_and_day_of_year(file_list):
    dates = []
    days_of_year = []
    for file in file_list:
        try:
            # Giả định format: Flood_YYYY_Day.tif
            parts = file.split("_")
            year_day = parts[1] + "_" + parts[2].split(".")[0]
            dates.append(year_day)
            
            date_str = year_day.replace("_", "-")
            date_obj = datetime.strptime(date_str, "%Y-%j")
            days_of_year.append(date_obj.timetuple().tm_yday)
        except Exception as e:
            print(f"Error parsing date from {file}: {e}")
    return dates, days_of_year

# --- 3. Hàm tạo đặc trưng chu kỳ (Sin/Cos) ---
def create_cyclical_features(day_of_year, max_day=365):
    day_sin = np.sin(2 * np.pi * np.array(day_of_year) / max_day)
    day_cos = np.cos(2 * np.pi * np.array(day_of_year) / max_day)
    return day_sin, day_cos

# --- 4. Hàm xử lý ảnh (Load -> Filter Blue -> Resize) ---
def preprocess_images(file_list, data_path, resize_dim=(256, 256)):
    processed_images = []
    
    # Thresholds
    blue_min = 100
    blue_max = 175
    
    print(f"Processing {len(file_list)} images...")
    
    for file in file_list:
        file_path = os.path.join(data_path, file)
        try:
            with rasterio.open(file_path) as src:
                if src.count == 1:
                    img_array = src.read(1)
                else:
                    # Average bands if multi-band
                    data = [src.read(i + 1) for i in range(src.count)]
                    img_array = np.mean(data, axis=0)
                
                # Normalize 0-255
                if img_array.max() - img_array.min() == 0:
                     img_normalized = np.zeros_like(img_array, dtype=np.uint8)
                else:
                    img_normalized = ((img_array - img_array.min()) / (img_array.max() - img_array.min()) * 255).astype(np.uint8)

                # Filter Blue Channel
                filtered_image = np.zeros_like(img_normalized)
                mask = (img_normalized >= blue_min) & (img_normalized <= blue_max)
                filtered_image[mask] = img_normalized[mask]
                
                # Resize
                pil_image = Image.fromarray(filtered_image)
                resized_image = pil_image.resize(resize_dim, resample=Image.BILINEAR)
                
                # Normalize 0-1
                final_image = np.array(resized_image) / 255.0
                processed_images.append(final_image)
                
        except Exception as e:
            print(f"Error processing {file}: {e}")

    return np.array(processed_images)

# --- 5. Hàm Windowing (Quan trọng nhất) ---
def generate_sliding_windows(images, dates, day_sin, day_cos, window_size, start_day, end_day):
    windows = []
    targets = []
    temporal_features = []
    target_temporal_features = []
    
    for i in range(window_size, len(dates)):
        # Parse target date info
        target_date = dates[i]
        # target_year = int(target_date[:4])
        target_day_val = int(target_date[5:]) # Lấy phần ngày (DDD)
        
        # Chỉ lấy dữ liệu trong khoảng ngày lũ (ví dụ tháng 6 -> tháng 12)
        if start_day <= target_day_val <= end_day:
            # 1. Window Images
            windows.append(images[i - window_size : i][..., None]) # (T, H, W, 1)
            
            # 2. Target Image
            targets.append(images[i][..., None]) # (H, W, 1)
            
            # 3. Temporal features cho window
            # Zip sin và cos lại thành cặp [sin, cos] cho từng ngày trong window
            win_temp = []
            for j in range(i - window_size, i):
                win_temp.append([day_sin[j], day_cos[j]])
            temporal_features.append(win_temp)
            
            # 4. Temporal features cho target
            target_temporal_features.append([day_sin[i], day_cos[i]])

    # Convert to numpy and reshape
    windows = np.array(windows)
    targets = np.array(targets)
    temporal_features = np.array(temporal_features) # (N, Window, 2)
    
    # Xử lý target temporal features để khớp dimension model mong đợi
    # Code gốc của bạn tile cái này ra thành (N, Window, 2)
    target_tf = np.array(target_temporal_features)
    target_tf = np.expand_dims(target_tf, axis=1) # (N, 1, 2)
    target_tf = np.tile(target_tf, (1, window_size, 1)) # (N, Window, 2)
    
    return windows, targets, temporal_features, target_tf

# --- 6. Hàm Merge Spatial + Temporal ---
def merge_spatial_temporal(windows, temporal_features, target_temporal_features):
    num_samples, seq_length, height, width, _ = windows.shape

    # Expand temporal features to (N, T, H, W, 2)
    temporal_expanded = np.tile(temporal_features[:, :, np.newaxis, np.newaxis, :], (1, 1, height, width, 1))

    # Expand target features
    target_date_expanded = np.tile(target_temporal_features[:, -1:, np.newaxis, np.newaxis, :], (1, height, width, 1))

    # Concatenate: Image(1) + Temp(2) = 3 channels
    merged_input = np.concatenate([windows, temporal_expanded], axis=-1)

    # Gán target date feature vào timestep cuối cùng (theo logic code cũ)
    merged_input[:, -1, :, :, 1:3] = np.squeeze(target_date_expanded, axis=1)

    # Output shapes:
    # X: (N, 12, 256, 256, 3)
    # y: (N, 256, 256, 1) - Note: code cũ bạn trả về windows[:, -1...] là sai logic nếu muốn predict step tiếp theo
    # Nhưng để khớp code cũ của bạn, tôi giữ nguyên logic lấy targets riêng.
    
    return merged_input