# Dog Emotion Detection System using Linear SVM
# For Google Colab implementation

import os
import numpy as np
import cv2
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib
from skimage.feature import hog
import pygame
import time
from google.colab.patches import cv2_imshow
from IPython.display import display, HTML, Audio

# Function to extract HOG features from images
def extract_hog_features(img):
    # Convert to grayscale if image is color
    if img.shape[-1] == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img
    
    # Resize image to a standard size
    img_resized = cv2.resize(img_gray, (128, 128))
    
    # Extract HOG features
    features, hog_image = hog(
        img_resized, 
        orientations=9, 
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), 
        visualize=True, 
        block_norm='L2-Hys'
    )
    
    return features, hog_image

# Function to load and preprocess images from folders
def load_data(base_dir, folders):
    features = []
    labels = []
    hog_images = []
    
    for folder in folders:
        folder_path = os.path.join(base_dir, folder)
        if not os.path.exists(folder_path):
            print(f"Warning: {folder_path} does not exist")
            continue
            
        emotion = folder.split('-')[-1]  # Extract emotion from folder name
        
        for filename in os.listdir(folder_path):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(folder_path, filename)
                img = cv2.imread(img_path)
                
                if img is None:
                    print(f"Warning: Could not read {img_path}")
                    continue
                    
                feature, hog_image = extract_hog_features(img)
                features.append(feature)
                labels.append(emotion)
                hog_images.append(hog_image)
    
    return np.array(features), np.array(labels), hog_images

# Function to train the model
def train_model(features, labels):
    # Create pipeline with scaling and Linear SVM
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, dual=True, max_iter=5000)
    )
    
    # Train the model
    model.fit(features, labels)
    return model

# Function to visualize HOG features
def visualize_hog(original_image, hog_image, prediction, confidence=None):
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(hog_image, cmap='gray')
    title = f'HOG Features\nPrediction: {prediction}'
    if confidence is not None:
        title += f'\nConfidence: {confidence:.2f}'
    plt.title(title)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# Function to respond to dog's emotion
def respond_to_emotion(emotion):
    if emotion in ['happy', 'relax']:
        print("🐕 Dog is happy or relaxed. Roaming around the pet.")
        print("The system is gently following the dog, giving it space to enjoy.")
        # Play happy/relaxing background sounds
        return Audio(filename="path_to_calm_music.mp3")
    
    elif emotion == 'angry':
        print("🐕 Dog seems angry or agitated. Playing soothing music to calm it down.")
        print("The system is keeping a safe distance and playing calming music.")
        # Play calming music
        return Audio(filename="path_to_soothing_music.mp3")
    
    elif emotion == 'sad':
        print("🐕 Dog seems sad. Approaching gently with a toy.")
        print("The system is approaching slowly and offering interaction.")
        # Play engaging sounds
        return Audio(filename="path_to_playful_sound.mp3")
    
    else:
        print("🐕 Emotion not recognized. Monitoring the dog.")
        return None

# Main execution code
def main():
    # Paths to the dataset folders
    train_base_dir = "/content/dataset/train"
    test_base_dir = "/content/dataset/test"
    
    # Folder names
    emotions = ['happy', 'angry', 'sad', 'relax']
    train_folders = [f"{emotion}" for emotion in emotions]
    test_folders = [f"{emotion}" for emotion in emotions]
    
    print("Loading training data...")
    train_features, train_labels, train_hog_images = load_data(train_base_dir, train_folders)
    
    print("Loading test data...")
    test_features, test_labels, test_hog_images = load_data(test_base_dir, test_folders)
    
    if len(train_features) == 0 or len(test_features) == 0:
        print("Error: No data could be loaded. Check your dataset paths.")
        return
    
    print(f"Training data: {train_features.shape[0]} samples")
    print(f"Test data: {test_features.shape[0]} samples")
    
    print("Training the model...")
    model = train_model(train_features, train_labels)
    
    # Save the model
    model_filename = 'dog_emotion_model.pkl'
    joblib.dump(model, model_filename)
    print(f"Model saved as {model_filename}")
    
    # Evaluate the model
    print("Evaluating the model...")
    predictions = model.predict(test_features)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(test_labels, predictions))
    
    # Print confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(test_labels, predictions)
    print(cm)
    
    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(emotions))
    plt.xticks(tick_marks, emotions, rotation=45)
    plt.yticks(tick_marks, emotions)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()
    
    # Test on a few sample images
    print("\nTesting on sample images...")
    for i in range(min(5, len(test_features))):
        # Get the prediction
        prediction = model.predict([test_features[i]])[0]
        true_label = test_labels[i]
        
        # Get original image
        # This is a workaround since we don't have the original test image filenames
        # In a real implementation, you'd keep track of the image paths
        sample_folder = os.path.join(test_base_dir, true_label)
        sample_files = [f for f in os.listdir(sample_folder) if f.endswith(('.jpg', '.jpeg', '.png'))]
        if sample_files:
            sample_img = cv2.imread(os.path.join(sample_folder, sample_files[0]))
            _, sample_hog = extract_hog_features(sample_img)
            
            print(f"Sample {i+1}: True emotion: {true_label}, Predicted: {prediction}")
            visualize_hog(sample_img, test_hog_images[i], prediction)
            
            # Demonstrate response
            response = respond_to_emotion(prediction)
            if response:
                display(response)
            
            print("-" * 50)

# For real-time processing using webcam
def real_time_detection(model_path='dog_emotion_model.pkl'):
    # Load the model
    model = joblib.load(model_path)
    
    # Initialize webcam (for actual implementation)
    # In Google Colab, we'll simulate this with a few test images instead
    
    print("Simulating real-time detection with test images...")
    test_base_dir = "/content/dataset/test"
    emotions = ['happy', 'angry', 'sad', 'relax']
    
    for emotion in emotions:
        emotion_folder = os.path.join(test_base_dir, emotion)
        if not os.path.exists(emotion_folder):
            continue
            
        sample_files = [f for f in os.listdir(emotion_folder) if f.endswith(('.jpg', '.jpeg', '.png'))]
        if sample_files:
            print(f"\nSimulating detection on a {emotion} dog image...")
            sample_img_path = os.path.join(emotion_folder, sample_files[0])
            frame = cv2.imread(sample_img_path)
            
            # Extract features
            features, hog_image = extract_hog_features(frame)
            
            # Make prediction
            prediction = model.predict([features])[0]
            
            # Display the result
            print(f"Detected emotion: {prediction}")
            visualize_hog(frame, hog_image, prediction)
            
            # Respond to the emotion
            response = respond_to_emotion(prediction)
            if response:
                display(response)
            
            print("Waiting 3 seconds before next detection...")
            time.sleep(3)

# Hardware integration code (conceptual)
def hardware_integration():
    """
    This function would contain code to interact with hardware components.
    For a real implementation, you would need:
    1. Motor control for movement around the pet
    2. Speaker control for playing music
    3. Sensor integration for additional inputs
    
    Since this is running in Google Colab, we're providing a conceptual implementation.
    """
    print("\nHardware Integration (Conceptual)")
    print("==================================")
    print("For a complete hardware implementation, you would need:")
    print("1. Raspberry Pi or Arduino for control")
    print("2. Motors for movement (following the dog)")
    print("3. Speakers for playing music/sounds")
    print("4. Camera module for continuous monitoring")
    print("5. Power supply and chassis")
    print("\nPseudo-code for hardware control:")
    print("""
    def move_around_pet():
        # Control motors to move at slow speed
        set_motor_speed(LEFT_MOTOR, SLOW_SPEED)
        set_motor_speed(RIGHT_MOTOR, SLOW_SPEED)
        # Use proximity sensors to maintain safe distance
        distance = read_proximity_sensor()
        if distance < MIN_SAFE_DISTANCE:
            stop_motors()
            
    def play_music(emotion):
        if emotion == 'angry':
            play_file('calming_music.mp3')
        elif emotion in ['happy', 'relax']:
            play_file('ambient_sounds.mp3')
        elif emotion == 'sad':
            play_file('playful_music.mp3')
            
    def main_loop():
        while True:
            # Capture image
            image = capture_camera_image()
            # Process image
            emotion = detect_emotion(image)
            # Respond
            if emotion in ['happy', 'relax']:
                move_around_pet()
            elif emotion == 'angry':
                stop_motors()
                play_music('angry')
            # etc.
    """)

if __name__ == "__main__":
    print("Dog Emotion Detection System")
    print("===========================")
    print("1. Training and evaluating the model")
    main()
    
    print("\n2. Simulating real-time detection")
    try:
        real_time_detection()
    except Exception as e:
        print(f"Error in real-time detection: {e}")
    
    print("\n3. Hardware integration concepts")
    hardware_integration()
