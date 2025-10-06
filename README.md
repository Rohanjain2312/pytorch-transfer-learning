# EfficientNet Transfer Learning in PyTorch

![GPU](https://img.shields.io/badge/GPU-Enabled-green)

## Overview
This notebook demonstrates **transfer learning** using multiple **EfficientNet architectures (B0–B4)** implemented in **PyTorch** for image classification with GPU acceleration.  
The models were trained utilizing Google Colab's NVIDIA GPU runtime, showcasing efficient training workflows leveraging hardware acceleration.  
It provides a structured workflow to train, evaluate, and compare models across different configurations such as datasets, epochs, and dropout rates, while tracking experiments through **TensorBoard**.

The project emphasizes clarity, reproducibility, and scalability, serving as a practical guide for applying transfer learning in computer vision tasks.

---

## Link to Google Colab Notebook
https://colab.research.google.com/drive/147boIjOkdHVHcVTDd_Dzv-5LwJnS-HFm?usp=sharing

## Hardware and Environment
This project was developed and tested in a GPU-enabled environment to accelerate training and evaluation processes.  
The primary environment details are as follows:

- Python 3.x  
- PyTorch with CUDA support  
- Google Colab NVIDIA GPU runtime  

You can verify CUDA availability in your environment using the following Python snippet:

```python
import torch
print("CUDA Available:", torch.cuda.is_available())
print("CUDA Device Name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No CUDA device found")
```

---

## Key Features
- **Transfer Learning with EfficientNet (B0–B4):** Utilizes pretrained ImageNet weights for fine-tuning models on a custom dataset.  
- **Unified Model Creation:** Includes a single `create_effnet()` function to dynamically generate any EfficientNet variant (B0–B7) with adjustable dropout.  
- **Experiment Tracking:** Integrates **TensorBoard** to visualize loss, accuracy, and model performance during training.  
- **Model Checkpointing:** Saves model weights along with corresponding test loss and accuracy metrics.  
- **Dynamic Best Model Selection:** Automatically identifies and loads the best-performing model based on evaluation metrics.  
- **Prediction Visualization:** Displays random test image predictions along with confidence scores for qualitative evaluation.

---

## How to Use

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/efficientnet-transfer-learning-pytorch.git
cd efficientnet-transfer-learning-pytorch
```

---

### 2. Open the Notebook

You can run the notebook either locally or in Google Colab.

#### Option A – Google Colab
1. Upload `EfficientNet_Transfer_Learning.ipynb` to Google Colab.  
2. Run all cells sequentially.

#### Option B – Local Jupyter
```bash
jupyter notebook EfficientNet_Transfer_Learning.ipynb
```

---

### 3. View TensorBoard Logs

Launch TensorBoard directly within the notebook to visualize metrics:
```python
%load_ext tensorboard
%tensorboard --logdir runs
```

---

### Repository Contents
- `EfficientNet_Transfer_Learning.ipynb` – complete notebook including data loading, training, evaluation, and visualization  
- `models/` – saved model checkpoints (.pth files)  
- `runs/` – TensorBoard experiment logs  

---