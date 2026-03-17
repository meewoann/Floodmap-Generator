# 🌊 Flood Forecasting System using ConvLSTM & U-Net

![Prediction Result](results/result_20.png)

This project presents a **flood prediction system** based on satellite time-series data, combining **ConvLSTM** and **U-Net** architectures. It provides a complete pipeline from satellite image preprocessing and model training to a web-based interface for visualization.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## Key Features

**Spatio-Temporal Analysis**  
  Processes both spatial and temporal information from multi-spectral satellite imagery.

  **Hybrid Deep Learning Architecture**
  - **ConvLSTM Encoder**: Captures temporal dependencies in sequential data.
  - **U-Net Decoder**: Reconstructs spatial details using skip connections for accurate flood mapping.

  **Feature Engineering**  
  Generates cyclical features (sin/cos) from date-time data to help the model learn seasonal patterns.

  **Web Interface**  
  Interactive UI that allows users to select a date and visualize flood predictions instantly.

## Project Structure
```
├── dataset/ # Raw satellite images (.tif)
├── processed_data/ # Preprocessed data (.npy)
├── checkpoints/ # Saved models (best_model.pth)
├── static/ # CSS and output images
│ └── style.css
├── templates/ # HTML templates
│ └── index.html
├── sandwich/ # Model architecture module
│ └── sandwich.py # ConvLSTMCell, UNetDecoder
├── preprocessing/ # Data processing module
│ └── prep.py # Cleaning, windowing, normalization
├── preprocess.py # Preprocessing script
├── train.py # Training script
├── predictor.py # Inference logic
├── app.py # Flask application (entry point)
└── README.md
```
Installation
Clone the repository:

```bash
git clone https://github.com/your-username/flood-prediction.git
cd flood-prediction
```
Install required dependencies:
```
pip install torch torchvision numpy matplotlib flask rasterio tqdm pillow
```
Usage
Step 1: Data Preprocessing
Place satellite .tif files into the dataset/ directory, then run:
```
python preprocess.py
```
Step 2: Model Training
```
python train.py
```

Step 3: Run Web Application
Start the web app:
```
python app.py
```
Then open your browser and go to: http://127.0.0.1:5000


Model Architecture
The model FloodConvLSTM_UNetHybrid is designed to process input sequences in the format: (Batch, Time, Channels, Height, Width):

**Encoder (ConvLSTM):** Consists of 3 ConvLSTM layers with strides = [1, 2, 2], reducing spatial resolution while capturing temporal dependencies through hidden states.  

**Bottleneck:** Uses the output from the final timestep of the deepest ConvLSTM layer.  

**Decoder (U-Net):** Uses transpose convolution for upsampling, with skip connections that concatenate encoder hidden states to corresponding decoder layers, helping recover fine spatial details such as flood boundaries.
