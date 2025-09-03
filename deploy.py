import cv2
import mediapipe as mp
import joblib
import subprocess
import threading
import time
from google.protobuf.json_format import MessageToDict
import queue

class FixedASLDetector:
    def __init__(self, model_path='clean_two_hand_asl_model.pkl'):
        # Load model
        try:
            self.model = joblib.load(model_path)
            print(f"✅ Model loaded: {list(self.model.classes_)}")
        except FileNotFoundError:
            print(f"❌ Model not found: {model_path}")
            exit()
        
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=2)
        self.mp_draw = mp.solutions.drawing_utils
        
        # Speech system
        self.speech_queue = queue.Queue()
        self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.speech_thread.start()
        
        # Detection variables - FIXED LOGIC
        self.current_sign = None
        self.stable_frames = 0
        self.last_spoken_sign = None
        self.last_speech_time = 0
        self.STABILITY_THRESHOLD = 10  # Frames to be stable
        self.SPEECH_COOLDOWN = 2.5     # Seconds between same sign speeches
        
        # Confidence tracking - CHANGED TO 30%
        self.confidence_history = []
        self.MIN_CONFIDENCE = 0.30  # ← CHANGED FROM 0.75 TO 0.30
    
    # ... rest of your code stays exactly the same ...
    def _speech_worker(self):
        """Background speech worker using PowerShell"""
        while True:
            try:
                text = self.speech_queue.get(timeout=1)
                if text is None:
                    break
                
                # PowerShell TTS command
                command = [
                    'powershell', '-Command',
                    f'Add-Type -AssemblyName System.Speech; '
                    f'$speak = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
                    f'$speak.Rate = 2; '
                    f'$speak.Volume = 100; '
                    f'$speak.Speak("{text}")'
                ]
                
                subprocess.run(command, shell=True, capture_output=True, timeout=5)
                print(f"🔊 SPOKE: {text}")
                
                self.speech_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Speech error: {e}")
    
    def should_speak(self, prediction):
        """FIXED: Determine if we should speak this prediction"""
        current_time = time.time()
        
        # Check if enough time has passed since last speech
        time_since_speech = current_time - self.last_speech_time
        
        # Speak if:
        # 1. It's a different sign than last spoken, OR
        # 2. Same sign but cooldown period has passed
        if (prediction != self.last_spoken_sign or 
            time_since_speech >= self.SPEECH_COOLDOWN):
            return True
        
        return False
    
    def speak_async(self, text):
        """Queue text for speech"""
        try:
            self.speech_queue.put_nowait(text)
            self.last_spoken_sign = text
            self.last_speech_time = time.time()
            print(f"📢 Queued for speech: {text}")
        except queue.Full:
            print("Speech queue full")
    
    def process_hands(self, results):
        """Extract landmarks from hands"""
        if not results.multi_hand_landmarks:
            return None, None, []
        
        left_landmarks = None
        right_landmarks = None
        hand_info = []
        
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            hand_label = MessageToDict(results.multi_handedness[idx])['classification'][0]['label']
            
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.y)
            
            if hand_label == 'Left':
                left_landmarks = landmarks
            else:
                right_landmarks = landmarks
                
            hand_info.append(hand_label)
        
        return left_landmarks, right_landmarks, hand_info
    
    def create_features(self, left_landmarks, right_landmarks):
        """Create 84-feature vector"""
        features = []
        
        # Left hand
        if left_landmarks:
            wrist_x, wrist_y = left_landmarks[0], left_landmarks[21]
            normalized_left = [(x - wrist_x) for x in left_landmarks[:21]] + \
                             [(y - wrist_y) for y in left_landmarks[21:]]
            features.extend(normalized_left)
        else:
            features.extend([0.0] * 42)
        
        # Right hand  
        if right_landmarks:
            wrist_x, wrist_y = right_landmarks[0], right_landmarks[21]
            normalized_right = [(x - wrist_x) for x in right_landmarks[:21]] + \
                              [(y - wrist_y) for y in right_landmarks[21:]]
            features.extend(normalized_right)
        else:
            features.extend([0.0] * 42)
        
        return features
    
    def run(self):
        """Main detection loop with FIXED speech logic"""
        cap = cv2.VideoCapture(0)
        
        print("🚀 FIXED ASL DETECTION - SPEAKS EVERY SIGN!")
        print("🔊 Fixed speech logic - will speak all detected signs")
        print("⚠️  30% confidence threshold - will speak more often!")
        print("⏱️  2.5 second cooldown between same signs")
        print("❌ Press ESC to exit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)
            
            display_text = "🖐️ Show hands to camera"
            confidence_text = ""
            speech_status = ""
            
            if results.multi_hand_landmarks:
                left_landmarks, right_landmarks, hand_info = self.process_hands(results)
                
                # Draw hands
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Make prediction
                features = self.create_features(left_landmarks, right_landmarks)
                
                try:
                    prediction = self.model.predict([features])[0]
                    confidence = max(self.model.predict_proba([features])[0])
                    
                    if confidence >= self.MIN_CONFIDENCE:  # NOW 30% INSTEAD OF 75%
                        # Update current sign tracking
                        if prediction == self.current_sign:
                            self.stable_frames += 1
                        else:
                            self.current_sign = prediction
                            self.stable_frames = 1
                        
                        display_text = f"🎯 {prediction}"
                        confidence_text = f"Confidence: {confidence:.1%}"
                        
                        # FIXED SPEECH LOGIC - SPEAKS MULTIPLE TIMES!
                        if (self.stable_frames >= self.STABILITY_THRESHOLD and 
                            self.should_speak(prediction)):
                            self.speak_async(prediction)
                            speech_status = "🔊 SPEAKING NOW!"
                            display_text += " (SPOKEN)"
                        elif self.stable_frames >= self.STABILITY_THRESHOLD:
                            time_left = self.SPEECH_COOLDOWN - (time.time() - self.last_speech_time)
                            speech_status = f"⏱️ Cooldown: {time_left:.1f}s"
                        else:
                            speech_status = f"⏳ Stabilizing... {self.stable_frames}/{self.STABILITY_THRESHOLD}"
                    
                    else:
                        display_text = f"🤔 {prediction} (very low confidence)"
                        confidence_text = f"Confidence: {confidence:.1%}"
                        speech_status = "❌ Too uncertain to speak (below 30%)"
                        self.stable_frames = 0
                        
                except Exception as e:
                    display_text = f"❌ Error: {e}"
                    confidence_text = ""
                    speech_status = ""
            else:
                # Reset when no hands
                self.current_sign = None
                self.stable_frames = 0
            
            # Clean UI display
            cv2.rectangle(frame, (10, 10), (frame.shape[1]-10, 120), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (frame.shape[1]-10, 120), (50, 50, 50), 2)
            
            cv2.putText(frame, display_text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, confidence_text, (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, speech_status, (20, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            
            # Hand count indicator
            hands_detected = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
            indicator_color = (0, 255, 0) if hands_detected > 0 else (0, 0, 255)
            cv2.circle(frame, (frame.shape[1] - 40, 40), 15, indicator_color, -1)
            cv2.putText(frame, str(hands_detected), (frame.shape[1] - 45, 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Progress bar for stability
            if self.stable_frames > 0:
                progress = min(self.stable_frames, self.STABILITY_THRESHOLD)
                bar_width = int((progress / self.STABILITY_THRESHOLD) * 200)
                cv2.rectangle(frame, (frame.shape[1] - 220, 70), (frame.shape[1] - 20, 85), (100, 100, 100), 2)
                cv2.rectangle(frame, (frame.shape[1] - 218, 72), (frame.shape[1] - 218 + bar_width, 83), (0, 255, 0), -1)
            
            cv2.putText(frame, "30% CONFIDENCE - SPEAKS MORE OFTEN!", (20, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow('ASL Detection - 30% Confidence Threshold', frame)
            
            if cv2.waitKey(1) & 0xFF == 27:
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.speech_queue.put(None)

def main():
    detector = FixedASLDetector()
    detector.run()

if __name__ == "__main__":
    main()
