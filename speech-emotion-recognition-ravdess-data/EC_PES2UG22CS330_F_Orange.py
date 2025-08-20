# Importing necessary libraries
import librosa
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Emotion dictionary mapping for the RAVDESS dataset
emotion_dict = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad', 
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}

# Function to extract basic features (MFCCs only) from an audio file
def extract_features(audio_path):
    try:
        print(f"Processing file: {audio_path}")
        y, sr = librosa.load(audio_path, sr=None)
        
        # Extracting MFCC features (most commonly used in speech recognition)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Return the mean of each MFCC coefficient
        mfccs_mean = np.mean(mfccs, axis=1)
        print(f"MFCCs shape: {mfccs.shape}, MFCCs mean: {mfccs_mean}")
        return mfccs_mean
    
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None  # Return None on failure

# Load dataset and extract features with filenames
def load_data_with_filenames(data_dir):
    X = []
    y = []
    filenames = []
    
    # Iterate over each actor folder
    for actor_folder in os.listdir(data_dir):
        actor_path = os.path.join(data_dir, actor_folder)
        
        if os.path.isdir(actor_path):  # Check if it is a directory
            for file in os.listdir(actor_path):
                if file.endswith('.wav'):
                    emotion_code = file.split('-')[2]
                    emotion = emotion_dict.get(emotion_code, "Unknown")  # Extract emotion label from filename
                    feature_vector = extract_features(os.path.join(actor_path, file))
                    
                    if feature_vector is not None:  # Only append if feature extraction is successful
                        X.append(feature_vector)
                        y.append(emotion)
                        filenames.append(file)  # Store the filename
    
    return np.array(X), np.array(y), filenames

# Loading data from the dataset
data_dir = '/Users/nagarajdooli/Downloads/Student/speech-emotion-recognition-ravdess-data/'  # Ensure this points to the correct dataset folder
X, y, filenames = load_data_with_filenames(data_dir)

# Check the shapes of X and y
print(f"Feature matrix shape: {X.shape}")
print(f"Labels shape: {y.shape}")

# Debugging: Check if features and labels were loaded correctly
if len(X) == 0 or len(y) == 0:
    print("Error: No features were extracted. Check dataset path and files.")
    exit()

# Encoding labels and standardizing features
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Splitting data into train and test sets
X_train, X_test, y_train, y_test, filenames_train, filenames_test = train_test_split(
    X_scaled, y_encoded, filenames, test_size=0.2, random_state=42)

# Building the MLPClassifier model
mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, activation='relu', solver='adam', random_state=42)
mlp.fit(X_train, y_train)

# Predicting the test set labels
y_pred = mlp.predict(X_test)

# Debugging: Check prediction output
print(f"Predicted Labels: {y_pred[:10]}")
print(f"Actual Labels: {y_test[:10]}")

# Printing the confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Printing the classification report
full_range_labels = np.arange(len(label_encoder.classes_))
print(classification_report(y_test, y_pred, labels=full_range_labels, target_names=label_encoder.classes_))

# Output file names with their predicted labels
predicted_emotions = label_encoder.inverse_transform(y_pred)
for file, emotion in zip(filenames_test, predicted_emotions):
    print(f"{file}   {emotion}")
