import cv2
import mediapipe as mp
import numpy as np
import joblib
import math

# --- Global Setup and Model Loading ---

# Load your trained model and label encoder
try:
    # Use joblib to load the model and encoder
    MODEL = joblib.load('yoga_pose_xgb_model.pkl')
    LABEL_ENCODER = joblib.load('yoga_pose_label_encoder.pkl')
    print("XGBoost Model and Label Encoder loaded successfully.")
except FileNotFoundError:
    print("Error: Model or Label Encoder files not found. Ensure 'yoga_pose_xgb_model.pkl' and 'yoga_pose_label_encoder.pkl' are in the same directory.")
    # Exit or use dummy values if files are critical
    MODEL = None
    LABEL_ENCODER = None

# MediaPipe setup
mp_pose = mp.solutions.pose
# Initialize the MediaPipe Pose object globally for efficiency
POSE = mp_pose.Pose(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    static_image_mode=False
)
mp_drawing = mp.solutions.drawing_utils

# Landmark indices (Constants for readability)
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
NOSE = 0


# --- Feature Calculation Functions ---

def calculate_angle(a, b, c):
    """Calculate angle between three points (in degrees)"""
    a = np.array(a)  # First point
    b = np.array(b)  # Middle point (vertex)
    c = np.array(c)  # End point
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

def calculate_tilt_angle(point1, point2):
    """Calculate tilt angle between two points"""
    # Note: Using atan2 ensures correct quadrant and range
    return math.degrees(math.atan2(point2[1] - point1[1], point2[0] - point1[0]))

def extract_full_features(results):
    """Extract all 149 features in the exact order as training data"""
    if not results.pose_landmarks:
        return None
    
    landmarks = results.pose_landmarks.landmark
    features = []
    
    # 1. Extract 132 landmark features (33 landmarks × 4 values each)
    for i in range(33):
        features.extend([
            landmarks[i].x,
            landmarks[i].y,
            landmarks[i].z,
            landmarks[i].visibility
        ])
    
    # Get key landmark coordinates for angle calculations
    def get_coord(idx):
        return [landmarks[idx].x, landmarks[idx].y]
    
    try:
        left_shoulder = get_coord(LEFT_SHOULDER)
        right_shoulder = get_coord(RIGHT_SHOULDER)
        left_elbow = get_coord(LEFT_ELBOW)
        right_elbow = get_coord(RIGHT_ELBOW)
        left_wrist = get_coord(LEFT_WRIST)
        right_wrist = get_coord(RIGHT_WRIST)
        left_hip = get_coord(LEFT_HIP)
        right_hip = get_coord(RIGHT_HIP)
        left_knee = get_coord(LEFT_KNEE)
        right_knee = get_coord(RIGHT_KNEE)
        left_ankle = get_coord(LEFT_ANKLE)
        right_ankle = get_coord(RIGHT_ANKLE)
    except IndexError:
        # Handle cases where landmarks might be missing (e.g., visibility too low)
        return None 

    # 2. Calculate 17 biomechanical angles
    angle_features = []
    
    try:
        # Joint angles (12)
        angle_features.append(calculate_angle(left_shoulder, left_elbow, left_wrist))
        angle_features.append(calculate_angle(right_shoulder, right_elbow, right_wrist))
        angle_features.append(calculate_angle(left_elbow, left_shoulder, left_hip))
        angle_features.append(calculate_angle(right_elbow, right_shoulder, right_hip))
        angle_features.append(calculate_angle(left_elbow, left_wrist, left_shoulder)) # Wrist angle approximation
        angle_features.append(calculate_angle(right_elbow, right_wrist, right_shoulder)) # Wrist angle approximation
        angle_features.append(calculate_angle(left_shoulder, left_hip, left_knee))
        angle_features.append(calculate_angle(right_shoulder, right_hip, right_knee))
        angle_features.append(calculate_angle(left_hip, left_knee, left_ankle))
        angle_features.append(calculate_angle(right_hip, right_knee, right_ankle))
        angle_features.append(calculate_angle(left_knee, left_ankle, left_hip)) # Ankle angle approximation
        angle_features.append(calculate_angle(right_knee, right_ankle, right_hip)) # Ankle angle approximation
        
        # Torso angles (2) - Reused hip angle logic from the notebook, assumes specific definition
        angle_features.append(calculate_angle(left_shoulder, left_hip, left_knee))
        angle_features.append(calculate_angle(right_shoulder, right_hip, right_knee))
        
        # Tilt angles (4)
        angle_features.append(calculate_tilt_angle(left_shoulder, right_shoulder)) # shoulder_shoulder_tilt_at_nose (Name mismatch with notebook, but using shoulder tilt)
        angle_features.append(calculate_tilt_angle(left_hip, right_hip)) # hip_hip_tilt_at_nose (Name mismatch, but using hip tilt)
        angle_features.append(calculate_tilt_angle(left_shoulder, right_shoulder))
        angle_features.append(calculate_tilt_angle(left_hip, right_hip))
        
    except Exception as e:
        # If any calculation fails, fill with zeros to maintain feature count
        print(f"Angle calculation failed: {e}. Filling with zeros.")
        angle_features = [0.0] * 17
    
    # Combine all features: 132 landmark + 17 angle = 149 total
    features.extend(angle_features)
    
    return np.array(features).reshape(1, -1)

# --- Prediction and Grading Functions ---

def get_pose_feedback(prediction_proba):
    """Generate feedback based on prediction confidence (Grading)"""
    confidence = np.max(prediction_proba)
    
    if confidence >= 0.95:
        return "Very Good ✅", (0, 255, 0)  # Green
    elif confidence >= 0.85:
        return "Good 👍", (0, 255, 255)    # Yellow  
    else:
        return "Needs Improvement ⚠️", (0, 165, 255)  # Orange

def process_frame(frame):
    """
    Main function to process a single frame for yoga pose detection and classification.
    Returns the annotated frame and prediction data.
    """
    # Ensure model is loaded before processing
    if MODEL is None or LABEL_ENCODER is None:
        # Return frame without processing if models failed to load
        return frame, "Model Not Loaded", 0.0, "Error", (255, 255, 255)

    # 1. Flip and Convert BGR to RGB
    frame = cv2.flip(frame, 1) # Flip frame horizontally for mirror effect
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False  # To improve performance
    
    # 2. Process with MediaPipe
    results = POSE.process(rgb_frame)
    rgb_frame.flags.writeable = True

    current_prediction = "Detecting..."
    current_confidence = 0.0
    current_feedback = "Position yourself"
    current_color = (255, 255, 255) # White

    if results.pose_landmarks:
        # 3. Draw pose landmarks
        mp_drawing.draw_landmarks(
            frame, 
            results.pose_landmarks, 
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
        )
        
        # 4. Extract features
        full_features = extract_full_features(results)
        
        if full_features is not None:
            try:
                # 5. Make prediction
                prediction = MODEL.predict(full_features)[0]
                prediction_proba = MODEL.predict_proba(full_features)
                
                # 6. Get pose name, confidence, and feedback
                current_prediction = LABEL_ENCODER.inverse_transform([prediction])[0]
                current_confidence = np.max(prediction_proba)
                current_feedback, current_color = get_pose_feedback(prediction_proba)
                
            except Exception as e:
                current_prediction = "Prediction Error"
                print(f"Prediction error: {e}")
                
    # 7. Display results on frame
    cv2.putText(frame, f"Pose: {current_prediction}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"Confidence: {current_confidence:.2f}", (10, 70), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Grade: {current_feedback}", (10, 110), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, current_color, 2)
    
    # Return the processed frame and the data required for the webpage
    return frame, current_prediction, current_confidence, current_feedback, current_color

# No 'if __name__ == "__main__":' block here, as it's meant to be imported.