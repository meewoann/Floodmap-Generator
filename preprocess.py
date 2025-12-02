import os
import numpy as np
import preprocessing.prep as du # Import file trên

# Cấu hình
DATA_PATH = 'dataset' # Folder chứa ảnh
SPLIT_INDEX = 457     # Index chia train/test
WINDOW_SIZE = 12
RESIZE_DIM = (256, 256) # Chuẩn hóa kích thước
OUTPUT_DIR = 'processed_data' # Nơi lưu file đã xử lý

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 1. Lấy danh sách file và sort
raw_files = [f for f in os.listdir(DATA_PATH) if f.endswith(('.tif', '.tiff'))]
# Sort theo: Flood_YYYY_Day.tif
raw_files.sort(key=lambda x: (x.split('_')[1], int(x.split('_')[-1].split('.')[0])))

print(f"Total files found: {len(raw_files)}")

# 2. Chia Train / Test (File names)
train_files = raw_files[:SPLIT_INDEX]
test_files = raw_files[SPLIT_INDEX:]

# Clean names
train_files_clean = du.clean_file_names(train_files)
test_files_clean = du.clean_file_names(test_files)

# 3. Xử lý ảnh (Nặng nhất - chỉ chạy 1 lần)
print("--- Preprocessing Train Images ---")
train_images = du.preprocess_images(train_files, DATA_PATH, RESIZE_DIM)

print("--- Preprocessing Test Images ---")
test_images = du.preprocess_images(test_files, DATA_PATH, RESIZE_DIM)

# 4. Tạo đặc trưng thời gian
print("--- Generating Temporal Features ---")
train_dates, train_doy = du.extract_dates_and_day_of_year(train_files_clean)
test_dates, test_doy = du.extract_dates_and_day_of_year(test_files_clean)

train_sin, train_cos = du.create_cyclical_features(train_doy)
test_sin, test_cos = du.create_cyclical_features(test_doy)

# 5. Tạo Sliding Windows
print("--- Creating Sliding Windows ---")
# Train: Lấy trong mùa lũ (ngày 177 - 337)
win_train, target_train, temp_train, target_temp_train = du.generate_sliding_windows(
    train_images, train_dates, train_sin, train_cos, WINDOW_SIZE, 177, 337
)

# Test: Lấy rộng hơn hoặc toàn bộ (ví dụ 1 - 366) để test
win_test, target_test, temp_test, target_temp_test = du.generate_sliding_windows(
    test_images, test_dates, test_sin, test_cos, WINDOW_SIZE, 1, 366
)

# 6. Merge & Save
print("--- Merging & Saving ---")
X_train = du.merge_spatial_temporal(win_train, temp_train, target_temp_train)
y_train = target_train

X_test = du.merge_spatial_temporal(win_test, temp_test, target_temp_test)
y_test = target_test

# Save to disk
np.save(os.path.join(OUTPUT_DIR, 'X_train.npy'), X_train)
np.save(os.path.join(OUTPUT_DIR, 'y_train.npy'), y_train)
np.save(os.path.join(OUTPUT_DIR, 'X_test.npy'), X_test)
np.save(os.path.join(OUTPUT_DIR, 'y_test.npy'), y_test)

print(f"Done! Data saved in '{OUTPUT_DIR}'")
print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")