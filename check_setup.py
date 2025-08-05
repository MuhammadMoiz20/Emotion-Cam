"""
Setup Verification Script
Checks if all dependencies are installed and CUDA is available.
"""

import sys

def check_python_version():
    """Check Python version."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("⚠️  Warning: Python 3.8+ is recommended")
        return False
    print("✓ Python version OK")
    return True

def check_torch():
    """Check PyTorch installation and CUDA availability."""
    try:
        import torch
        print(f"\nPyTorch version: {torch.__version__}")
        
        # Check CUDA
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"✓ CUDA is available!")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  cuDNN version: {torch.backends.cudnn.version()}")
            print(f"  GPU device: {torch.cuda.get_device_name(0)}")
            print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("⚠️  CUDA is not available. Training will use CPU (slower).")
            print("   To enable CUDA, install PyTorch with CUDA support:")
            print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        
        return True
    except ImportError:
        print("❌ PyTorch is not installed!")
        print("   Install with: pip install torch torchvision")
        return False

def check_opencv():
    """Check OpenCV installation."""
    try:
        import cv2
        print(f"\nOpenCV version: {cv2.__version__}")
        print("✓ OpenCV is installed")
        return True
    except ImportError:
        print("\n❌ OpenCV is not installed!")
        print("   Install with: pip install opencv-python")
        return False

def check_kagglehub():
    """Check kagglehub installation."""
    try:
        import kagglehub
        print(f"\nkagglehub is installed")
        print("✓ kagglehub is ready")
        return True
    except ImportError:
        print("\n❌ kagglehub is not installed!")
        print("   Install with: pip install kagglehub")
        return False

def check_other_dependencies():
    """Check other dependencies."""
    dependencies = {
        'numpy': 'numpy',
        'PIL': 'Pillow',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'tqdm': 'tqdm'
    }
    
    all_ok = True
    print("\nChecking other dependencies...")
    
    for module, package in dependencies.items():
        try:
            __import__(module)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ❌ {package} is missing")
            all_ok = False
    
    return all_ok

def check_webcam():
    """Check if webcam is accessible."""
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("\n✓ Webcam is accessible")
            cap.release()
            return True
        else:
            print("\n⚠️  Webcam not accessible (may be in use or not available)")
            return False
    except:
        print("\n⚠️  Could not check webcam")
        return False

def main():
    """Run all checks."""
    print("=" * 60)
    print("Emotion Detection Project - Setup Verification")
    print("=" * 60)
    
    checks = [
        ("Python Version", check_python_version),
        ("PyTorch & CUDA", check_torch),
        ("OpenCV", check_opencv),
        ("Kaggle Hub", check_kagglehub),
        ("Other Dependencies", check_other_dependencies),
        ("Webcam", check_webcam),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ Error checking {name}: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    
    all_passed = True
    for name, result in results:
        status = "✓ PASS" if result else "❌ FAIL"
        print(f"{status}: {name}")
        if not result:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 All checks passed! You're ready to go!")
        print("\nNext steps:")
        print("1. Download dataset: python download_dataset.py")
        print("2. Train model: python train.py --dataset_path <path>")
        print("3. Run webcam: python emotion_cam.py --model models/best_model.pth")
    else:
        print("⚠️  Some checks failed. Please install missing dependencies.")
        print("   Run: pip install -r requirements.txt")
    print("=" * 60)

if __name__ == "__main__":
    main()

