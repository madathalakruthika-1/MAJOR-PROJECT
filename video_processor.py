import cv2
import numpy as np
from ultralytics import YOLO
import os

class VideoProcessor:
    def __init__(self):
        # Load the main YOLO model for person detection
        try:
            # Note: Can swap yolov8n.pt for yolov8s.pt (small) or yolov8m.pt (medium) if I need even higher accuracy and my computer's GPU can handle it.
            self.person_model = YOLO("yolov8n.pt")
        except Exception as e:
            print(f"Error loading yolov8n.pt: {e}")
            self.person_model = None

        # Load the weapon model if available
        self.weapon_model = None
        # --- SWAP YOUR CUSTOM MODEL HERE ---
        # When your custom model is ready, uncomment the check for 'weapon_model.pt' 
        # and load it directly. For now, we are using yolov8n.pt as a mock fallback.
        # if os.path.exists("weapon_model.pt"):
        #     self.weapon_model = YOLO("weapon_model.pt")
        # else:
        #     print("weapon_model.pt not found. Weapon detection disabled.")
        try:
            self.weapon_model = YOLO("yolov8n.pt") # Mock fallback
            print("Using yolov8n.pt as a mock fallback for weapon detection (classes 43, 34).")
        except Exception as e:
            print(f"Error loading mock weapon model: {e}")

        self.color_ranges = {
            "Red": [
                (np.array([0, 120, 70]), np.array([10, 255, 255])),
                (np.array([160, 120, 70]), np.array([180, 255, 255]))
            ],
            "Blue": [
                (np.array([90, 100, 100]), np.array([130, 255, 255]))
            ],
            "Green": [
                (np.array([35, 100, 100]), np.array([85, 255, 255]))
            ],
            "Black": [
                (np.array([0, 0, 0]), np.array([180, 255, 50]))
            ],
            "White": [
                (np.array([0, 0, 200]), np.array([180, 50, 255]))
            ]
        }

    def check_color_match(self, frame_hsv, bbox, target_color):
        if not target_color or target_color not in self.color_ranges:
            return False
            
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure coordinates are within frame bounds
        h, w = frame_hsv.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return False

        # Focus on the Torso: upper half or middle section of the bounding box
        torso_y1 = y1 + int((y2 - y1) * 0.1) # skip the head
        torso_y2 = y1 + int((y2 - y1) * 0.6) # down to middle section
        
        if torso_y2 <= torso_y1:
            return False

        roi_hsv = frame_hsv[torso_y1:torso_y2, x1:x2]
        
        total_pixels = roi_hsv.shape[0] * roi_hsv.shape[1]
        if total_pixels == 0:
            return False

        ranges = self.color_ranges[target_color]
        combined_mask = None
        
        for lower, upper in ranges:
            mask = cv2.inRange(roi_hsv, lower, upper)
            if combined_mask is None:
                combined_mask = mask
            else:
                combined_mask = cv2.bitwise_or(combined_mask, mask)
                
        match_pixels = cv2.countNonZero(combined_mask)
        match_ratio = match_pixels / total_pixels
        
        # If greater than 30%, consider it a positive match
        return match_ratio > 0.30

    def process_frame(self, frame, target_color=None):
        crowd_count = 0
        missing_person_count = 0
        weapon_detected = False
        
        if frame is None:
            return frame, crowd_count, weapon_detected

        # Clone frame for drawing
        display_frame = frame.copy()
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 1. Person Detection
        if self.person_model:
            # Optimized for dense crowds: increased imgsz, lowered conf, adjusted iou
            results = self.person_model(frame, classes=[0], imgsz=1024, conf=0.25, iou=0.60, verbose=False) # class 0 is person
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Get coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    
                    crowd_count += 1
                    
                    # Missing Person Search Logic
                    is_match = self.check_color_match(frame_hsv, (x1, y1, x2, y2), target_color)
                    
                    if is_match and target_color and target_color.lower() == 'white':
                        missing_person_count += 1
                        cv2.rectangle(display_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4) # Thick RED
                        cv2.putText(display_frame, "Missing Person Match", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    elif is_match:
                        missing_person_count += 1
                        cv2.rectangle(display_frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 4) # Thick BLUE for missing person
                        cv2.putText(display_frame, "MATCH FOUND", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    else:
                        cv2.rectangle(display_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2) # GREEN default for person
                        cv2.putText(display_frame, f"Person {conf:.2f}", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


        # 2. Weapon Detection
        if self.weapon_model:
            # We are using classes 43 (knife) and 34 (baseball bat) as mock weapons.
            # When you use your custom model, you can remove `classes=[43, 34]` if your model 
            # only detects weapons, or update it to the specific class IDs of your threats.
            weapon_results = self.weapon_model(frame, classes=[43, 34], verbose=False)
            for result in weapon_results:
                boxes = result.boxes
                for box in boxes:
                    conf = float(box.conf[0])
                    # Strict confidence threshold
                    if conf > 0.7:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        cv2.rectangle(display_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 6) # Thick RED
                        cv2.putText(display_frame, f"WEAPON {conf:.2f}", (int(x1), int(y1)-15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                        weapon_detected = True

        # 3. Dynamic HUD Overlay (covering up the baked-in one in the dummy video)
        h, w = display_frame.shape[:2]
        hud_w = 260
        hud_h = 100 if not target_color else 130
        
        # Draw solid black rectangle to hide the baked-in HUD
        cv2.rectangle(display_frame, (w - hud_w - 20, 20), (w - 20, 20 + hud_h), (0, 0, 0), -1)
        # Draw our clean dynamic border
        cv2.rectangle(display_frame, (w - hud_w - 20, 20), (w - 20, 20 + hud_h), (0, 255, 0), 2)
        
        # Draw dynamic text
        cv2.putText(display_frame, "AI SURVEILLANCE", (w - hud_w - 5, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, f"People Count: {crowd_count}", (w - hud_w - 5, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(display_frame, f"Weapons: {1 if weapon_detected else 0}", (w - hud_w - 5, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if weapon_detected else (255, 255, 255), 1)
        
        # Only show Missing Person counter if actively searching
        if target_color:
            cv2.putText(display_frame, f"Missing Person: {missing_person_count}", (w - hud_w - 5, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)

        return display_frame, crowd_count, weapon_detected
