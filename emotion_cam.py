"""
Real-time Emotion Detection from Webcam
Uses trained model to detect emotions from live webcam feed.
"""

import torch
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

from model import EmotionCNN, get_emotion_label

# Check CUDA availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class EmotionDetector:
    """
    Real-time emotion detector using webcam feed.
    """
    
    def __init__(self, model_path, use_cuda=True):
        """
        Initialize the emotion detector.
        
        Args:
            model_path (str): Path to trained model checkpoint
            use_cuda (bool): Whether to use CUDA if available
        """
        self.device = device if use_cuda and torch.cuda.is_available() else torch.device('cpu')
        
        # Load model
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.model = EmotionCNN(num_classes=7).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded successfully!")
        print(f"Validation accuracy: {checkpoint.get('val_acc', 'N/A'):.2f}%")
        
        # Image preprocessing (same as training)
        self.transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        # Initialize face detector (using Haar Cascade)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        if self.face_cascade.empty():
            print("Warning: Could not load face cascade. Face detection may not work.")
    
    def detect_faces(self, frame):
        """
        Detect faces in the frame.
        
        Args:
            frame: BGR image frame from webcam
            
        Returns:
            list: List of (x, y, w, h) bounding boxes for detected faces
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(48, 48)
        )
        return faces
    
    def predict_emotion(self, face_roi):
        """
        Predict emotion from face region.
        
        Args:
            face_roi: Grayscale face image (numpy array)
            
        Returns:
            tuple: (emotion_label, confidence_score)
        """
        # Convert to PIL Image
        face_pil = Image.fromarray(face_roi, mode='L')
        
        # Preprocess
        input_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            emotion_idx = predicted.item()
            confidence_score = confidence.item()
            emotion_label = get_emotion_label(emotion_idx)
        
        return emotion_label, confidence_score
    
    def run(self, camera_index=0):
        """
        Run real-time emotion detection from webcam.
        
        Args:
            camera_index (int): Camera device index (default: 0)
        """
        # Open webcam
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_index}")
            return
        
        print("\n" + "=" * 60)
        print("Emotion Detection Started!")
        print("Press 'q' to quit")
        print("=" * 60)
        
        fps_counter = 0
        fps_time = cv2.getTickCount()
        fps = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            faces = self.detect_faces(frame)
            
            # Process each detected face
            for (x, y, w, h) in faces:
                # Extract face region
                face_roi = frame[y:y+h, x:x+w]
                face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                
                # Predict emotion
                emotion, confidence = self.predict_emotion(face_gray)
                
                # Draw bounding box
                color = (0, 255, 0) if confidence > 0.5 else (0, 165, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Draw emotion label and confidence
                label_text = f"{emotion} ({confidence:.2f})"
                label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                # Background rectangle for text
                cv2.rectangle(
                    frame,
                    (x, y - label_size[1] - 10),
                    (x + label_size[0], y),
                    color,
                    -1
                )
                
                # Text
                cv2.putText(
                    frame,
                    label_text,
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
            
            # Calculate and display FPS
            fps_counter += 1
            if fps_counter % 30 == 0:
                fps = 30.0 / ((cv2.getTickCount() - fps_time) / cv2.getTickFrequency())
                fps_time = cv2.getTickCount()
            
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
            
            # Display device info
            device_text = f"Device: {self.device.type.upper()}"
            cv2.putText(
                frame,
                device_text,
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            # Show frame
            cv2.imshow('Emotion Detection', frame)
            
            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\nEmotion detection stopped.")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time Emotion Detection from Webcam')
    parser.add_argument('--model', type=str, default='models/best_model.pth',
                       help='Path to trained model (default: models/best_model.pth)')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index (default: 0)')
    parser.add_argument('--no_cuda', action='store_true',
                       help='Disable CUDA even if available')
    
    args = parser.parse_args()
    
    detector = EmotionDetector(args.model, use_cuda=not args.no_cuda)
    detector.run(camera_index=args.camera)

