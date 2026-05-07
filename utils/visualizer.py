import cv2
import numpy as np

def draw_plate_overlay(image, results):
    """Draws a premium overlay on the image with plate numbers and risk levels."""
    overlay = image.copy()
    
    for res in results:
        bbox = res['bbox'] # [x1, y1, x2, y2]
        plate = res['plate']
        risk = res['risk']
        
        # Color based on risk
        color = (0, 255, 0) # Green (Low)
        if risk == 'MEDIUM_RISK': color = (0, 165, 255) # Orange
        elif risk == 'HIGH_RISK': color = (0, 0, 255) # Red
        
        # Draw bounding box (Thick)
        cv2.rectangle(image, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), color, 3)
        
        # Draw Label Background
        label = f"{plate} ({risk})"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.8, 1)
        cv2.rectangle(image, (int(bbox[0]), int(bbox[1]) - h - 15), (int(bbox[0]) + w + 10, int(bbox[1])), color, -1)
        
        # Draw Plate Text
        cv2.putText(image, label, (int(bbox[0]) + 5, int(bbox[1]) - 10), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
                    
    # Blend overlay for a premium translucent effect inside the box if desired
    return image

if __name__ == "__main__":
    print("Visualizer Utility Ready.")
