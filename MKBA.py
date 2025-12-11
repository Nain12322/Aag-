import cv2
import numpy as np
import pygame


pygame.mixer.init()


try:
    pygame.mixer.music.load('maka-bhosda-aag-meme-amitabh-bachan-made-with-Voicemod.mp3')
except:
    print("Warning: alarm.mp3 not found. Please add an alarm sound file.")


alarm_playing = False

def start_alarm():
    """Start playing alarm sound in loop"""
    global alarm_playing
    if not alarm_playing:
        try:
            pygame.mixer.music.play(-1)  
            alarm_playing = True
        except:
            pass

def stop_alarm():
    """Stop playing alarm sound"""
    global alarm_playing
    if alarm_playing:
        pygame.mixer.music.stop()
        alarm_playing = False


cap = cv2.VideoCapture(0)

print("Fire Detection System Started - BALANCED MODE")
print("Press 'q' to quit")

while True:
    
    ret, frame = cap.read()
    
    if not ret:
        break
    
    
    blur = cv2.GaussianBlur(frame, (11, 11), 0)
    
    
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    
   
    lower1 = np.array([0, 100, 150])
    upper1 = np.array([15, 255, 255])
    
    
    lower2 = np.array([15, 80, 150])
    upper2 = np.array([30, 255, 255])
    
   
    lower3 = np.array([20, 50, 220])
    upper3 = np.array([40, 200, 255])
   
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask3 = cv2.inRange(hsv, lower3, upper3)
    
    mask = cv2.bitwise_or(mask1, mask2)
    mask = cv2.bitwise_or(mask, mask3)
    
    
    v_channel = hsv[:, :, 2]
    
    
    _, bright_mask = cv2.threshold(v_channel, 200, 255, cv2.THRESH_BINARY)
    
    
    mask = cv2.bitwise_and(mask, bright_mask)
    
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    
    fire_detected = False
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        
        if area > 40:
            (x, y, w, h) = cv2.boundingRect(contour)
            
            
            if y+h > frame.shape[0] or x+w > frame.shape[1]:
                continue
                
            
            roi_hsv = hsv[y:y+h, x:x+w]
            roi_v = v_channel[y:y+h, x:x+w]
            
            
            avg_saturation = np.mean(roi_hsv[:, :, 1])
            avg_hue = np.mean(roi_hsv[:, :, 0])
            avg_brightness = np.mean(roi_v)
            max_brightness = np.max(roi_v)
            
            
            is_bright = max_brightness > 230 and avg_brightness > 180
            has_flame_hue = (avg_hue >= 0 and avg_hue <= 35)
            has_saturation = avg_saturation > 80
            
            if is_bright and has_flame_hue and has_saturation:
                fire_detected = True
                
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                
                
                cv2.putText(frame, f"FIRE DETECTED!", (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
               
                debug_text = f"H:{int(avg_hue)} S:{int(avg_saturation)} V:{int(max_brightness)}"
                cv2.putText(frame, debug_text, 
                           (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
   
    if fire_detected:
        start_alarm()
    else:
        stop_alarm()
    
    
    if fire_detected:
        cv2.putText(frame, "*** FIRE DETECTED ***", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    else:
        cv2.putText(frame, "Monitoring...", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
   
    cv2.imshow('Fire Detection', frame)
    cv2.imshow('Mask', mask)
    
   
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


stop_alarm()
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
