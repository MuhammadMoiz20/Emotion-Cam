# Emotion Detection from Webcam using FER 2013 Dataset

A real-time emotion detection system that uses a Convolutional Neural Network (CNN) trained on the FER 2013 dataset to detect emotions from webcam video feed. The project leverages CUDA for GPU acceleration during both training and inference.

## 🎯 Project Overview

This project implements an end-to-end emotion detection pipeline:

1. **Dataset**: FER 2013 (Facial Expression Recognition 2013)
   - 7 emotion classes: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
   - 48x48 grayscale images
   - ~35,000 training images

2. **Model Architecture**: Deep CNN with:
   - 3 convolutional blocks with batch normalization
   - Dropout layers for regularization
   - Fully connected layers for classification

3. **Real-time Inference**: Live webcam feed with face detection and emotion prediction

## 📋 Requirements

# Emotion-Cam

Real-time facial emotion recognition using PyTorch and OpenCV, trained on FER2013. This project provides a complete pipeline: environment checks, dataset download, preprocessing and augmentation, model training with checkpoints, evaluation, and a live webcam demo.

## Features
- Real-time emotion inference via webcam using `emotion_cam.py`
- Clean data loaders with augmentation and validation split (`data_loader.py`)
- Configurable training loop with checkpoints and best-model saving (`train.py` → `models/`)
- Simple, modular CNN model (`model.py`)
- One-command dataset download via KaggleHub (`download_dataset.py`)
- Environment sanity checks (`check_setup.py`)

## Project Structure
- `emotion_cam.py`: Webcam inference app.
- `train.py`: Train/evaluate the model on FER2013.
- `model.py`: Model definition.
- `data_loader.py`: Transforms and data loaders (train/val/test).
- `download_dataset.py`: Fetches FER2013 dataset via KaggleHub.
- `check_setup.py`: Verifies Python, PyTorch, CUDA, and OpenCV availability.
- `models/`: Saved checkpoints and `best_model.pth`.
- `requirements.txt`: Python dependencies.
- `virtual/`: Pre-created virtual environment (Windows).

## Prerequisites
- Windows 10/11 with PowerShell 5.1 (default shell)
- Python 3.11 recommended
- Optional: NVIDIA GPU with compatible CUDA for faster training

## Quick Start

### 1) Activate the virtual environment
Use the provided environment at `virtual/`:

```powershell

## 🚀 Quick Start


If you prefer a fresh env:

```powershell
### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2) Verify setup

```powershell

**Note**: If you have CUDA, make sure to install PyTorch with CUDA support:

This prints versions and confirms required packages (torch, torchvision, cv2, etc.). If CUDA is available, it will be reported.

### 3) Download the FER2013 dataset

```powershell
```bash
# For CUDA 11.8

This script uses KaggleHub to download and arrange FER2013 with `train/` and `test/` subfolders. If you already have FER2013, make sure the directory layout matches:

```
<dataset_root>/
   train/
      <class folders>
   test/
      <class folders>
```

### 4) Train the model

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Download Dataset

```bash
python download_dataset.py
```

Training saves checkpoints per epoch and `best_model.pth` into `models/`.

### 5) Run the webcam demo

```powershell

This downloads FER 2013 using Kaggle Hub. The exported format contains `train/` and `test/` folders (each with class subfolders). Point the training script to the top-level directory that contains those two folders.

Press `q` to quit the camera window. The predicted emotion is overlayed on the video feed.

## How It Works

### Data Loading and Augmentation
- Grayscale conversion and resize to 48×48
- Random horizontal flip and small rotations for train
- Normalization with mean=std=0.5
- Train/val split (90/10) with fixed seed; validation uses non-augmented transforms

See `data_loader.py` for details.

### Model
- Lightweight CNN suitable for 48×48 grayscale inputs
- Output classes match FER2013 labels

See `model.py` for the exact architecture.

### Training
- Standard cross-entropy loss, Adam/SGD (depending on implementation)
- Periodic evaluation on validation set
- Checkpoints saved in `models/`; best model tracked by validation accuracy

See `train.py` for hyperparameters and training loop.

### Inference
- Loads `best_model.pth`
- Captures frames from the default webcam (`cv2.VideoCapture(0)`)
- Preprocesses frames to match training transforms
- Displays prediction with overlay text

See `emotion_cam.py` for runtime options.

## Configuration & CLI
Most scripts support CLI flags. Run `-h` for help, e.g.:

```powershell

### 3. Train the Model


## Troubleshooting
- OpenCV cannot open camera: Ensure another app isn’t using the webcam; try `cv2.VideoCapture(1)` for non-default devices.
- Slow training on CPU: Reduce `--batch-size`, `--workers`, or install GPU-enabled PyTorch.
- CUDA not detected: Confirm GPU drivers and that your PyTorch build matches your CUDA toolkit.
- Dataset not found: Verify the `--data` path has `train/` and `test/` subfolders.
- Import errors: Reactivate the venv and `pip install -r requirements.txt`.

## Performance Tips
- Use a GPU and increase batch size to utilize VRAM.
- Experiment with learning rate and augmentation for better generalization.
- Save intermediate checkpoints to recover or fine-tune.

## License
This project is intended for educational and research use. Please ensure compliance with FER2013 dataset licensing terms.

## Acknowledgments
- FER2013 dataset authors
- PyTorch, Torchvision, and OpenCV communities

---

Documentation update: Expanded guidance and setup notes (Oct 2025).
```bash
python train.py --dataset_path <path_to_dataset> --epochs 50 --batch_size 64
```

**Arguments**:
- `--dataset_path`: Path to the directory containing `train/` and `test/`
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--save_dir`: Directory to save models (default: models)

**Example**:
```bash
python train.py --dataset_path ~/.cache/kagglehub/datasets/msambare/fer2013/versions/1 --epochs 50 --batch_size 64
```

### 4. Run Real-time Emotion Detection

```bash
python emotion_cam.py --model models/best_model.pth --camera 0
```

**Arguments**:
- `--model`: Path to trained model (default: models/best_model.pth)
- `--camera`: Camera index (default: 0)
- `--no_cuda`: Disable CUDA even if available

Press 'q' to quit the webcam feed.

## 📁 Project Structure

```
Emotion-Cam/
├── download_dataset.py      # Dataset download script
├── data_loader.py           # Data loading and preprocessing
├── model.py                 # CNN model architecture
├── train.py                 # Training script
├── emotion_cam.py           # Real-time webcam inference
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🧠 Model Architecture Details

The CNN model consists of:

1. **Convolutional Blocks** (3 blocks):
   - Each block has 2 convolutional layers with batch normalization
   - Max pooling for downsampling
   - Dropout (0.25) for regularization

2. **Fully Connected Layers**:
   - 256×6×6 → 512 → 256 → 7 (output classes)
   - Dropout (0.5) in FC layers

3. **Total Parameters**: ~2.5M trainable parameters

## 📊 Training Process

The training script includes:
- **Data Augmentation**: Random horizontal flips and rotations
- **Learning Rate Scheduling**: Reduces LR on plateau
- **Early Stopping**: Saves best model based on validation accuracy
- **CUDA Support**: Automatic GPU detection and usage
- **Progress Tracking**: Real-time loss and accuracy display

Training outputs:
- `best_model.pth`: Best model checkpoint
- `checkpoint_epoch_X.pth`: Periodic checkpoints
- `training_history.png`: Training curves

## 🎥 Real-time Detection Features

- **Face Detection**: Uses OpenCV Haar Cascade
- **Emotion Prediction**: Real-time inference with confidence scores
- **Visual Feedback**: Bounding boxes and labels on detected faces
- **Performance Metrics**: FPS counter and device info
- **CUDA Acceleration**: GPU-accelerated inference

## 🔧 Technical Details

### CUDA Usage

The project automatically detects and uses CUDA if available:
- Training: Batch processing on GPU
- Inference: Single-frame processing on GPU
- Data Loading: `pin_memory=True` for faster GPU transfer

### Data Preprocessing

- Images normalized to [-1, 1] range
- 48×48 grayscale input (FER 2013 standard)
- Training augmentation: horizontal flips, rotations

### Performance Optimization

- Batch normalization for faster convergence
- Dropout for regularization
- Learning rate scheduling
- GPU memory optimization with `pin_memory`

## 📈 Expected Results

With proper training (50+ epochs):
- **Training Accuracy**: ~70-80%
- **Validation Accuracy**: ~60-70%
- **Test Accuracy**: ~60-70%

Note: FER 2013 is a challenging dataset, and these accuracies are typical for this task.

## 🐛 Troubleshooting

### CUDA Issues
- Verify CUDA installation: `nvidia-smi`
- Check PyTorch CUDA: `python -c "import torch; print(torch.cuda.is_available())"`
- Install correct PyTorch version for your CUDA version

### Dataset Issues
- Ensure Kaggle credentials are set up for `kagglehub`
- Check that `--dataset_path` points to the folder with `train/` and `test/`
- Delete stale downloads in `~/.cache/kagglehub/.../fer2013` and re-run the download if structure looks wrong

### Webcam Issues
- Try different camera indices: `--camera 1`, `--camera 2`
- Check camera permissions
- Ensure OpenCV can access camera

## 📚 References

- [FER 2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [OpenCV Documentation](https://docs.opencv.org/)

## 📝 License

This project is for educational purposes. Please refer to the FER 2013 dataset license for dataset usage terms.

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

---

**Happy Emotion Detecting! 😊**

---

## Author
- Muhammad Moiz — GitHub: [@MuhammadMoiz20](https://github.com/MuhammadMoiz20)

Documentation update: Added author signature and profile link (Nov 2025).

