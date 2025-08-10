"""
Dataset Download Script for FER 2013
Downloads and prepares the FER 2013 dataset for emotion detection training.
"""

import kagglehub
import os
from pathlib import Path

def download_fer2013():
    """
    Download the FER 2013 dataset using kagglehub.
    
    Returns:
        str: Path to the downloaded dataset directory
    """
    print("Downloading FER 2013 dataset...")
    print("This may take a few minutes depending on your internet connection...")
    
    # Download latest version
    path = kagglehub.dataset_download("msambare/fer2013")
    
    print(f"\n✓ Dataset downloaded successfully!")
    print(f"Path to dataset files: {path}")
    
    # List contents
    dataset_path = Path(path)
    if dataset_path.exists():
        print("\nDataset structure:")
        for item in sorted(dataset_path.iterdir()):
            if item.is_dir():
                print(f"  📁 {item.name}/")
            else:
                print(f"  📄 {item.name}")
    
    return str(path)

if __name__ == "__main__":
    dataset_path = download_fer2013()
    print(f"\nDataset ready at: {dataset_path}")

