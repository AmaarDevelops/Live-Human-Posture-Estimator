from ultralytics import YOLO
import cv2
import numpy as np
import time
from playsound import playsound
import threading


model = YOLO('runs/pose/yolov8n_pose_estimation_check/weights/best.pt')

L_SHOULDER = 5
L_HIP = 11

# For neck angle
L_EAR = 3

# For right side
R_SHOULDER = 6
R_HIP = 12
R_EAR = 4



# -- All the mathematical calculations --------

def calculate_angle(keypoints,p1_index,p2_index):

    try:
        # p1 : shoulder, p2 : Hip
        p1 = keypoints[p1_index]
        p2 = keypoints[p2_index]

        # Body segment (HIP - Shoulder)
        vector_a = p2 - p1

        # Vector b : vertical reference : Straight up
        vector_b = np.array([0,-100]) # x , y

        # Calulcate the Dot product (A . B)
        dot_product = np.dot(vector_a,vector_b)

        # Calculate magnitude (|A| and |B|)
        magnitude_a = np.linalg.norm(vector_a)
        magnitude_b = np.linalg.norm(vector_b)

        # Calculate cosine and angle (in degrees)
        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        # Clamp value to prevent arccos from failing due to float precision (must be between -1 and 1)
        cosine_angle =  np.clip(dot_product  / (magnitude_a * magnitude_b), -1.0,1.0)

        # Covert to degrees
        angle_red = np.arccos(cosine_angle)
        angle_deg = np.degrees(angle_red)

        return angle_deg

    except IndexError:
        return 0.0


# IDEAL ANGLES
ideal_back_angle = [180.0]
ideal_neck_angle =  [90.0]

# Max deviations
max_back_deviation = 15.0
max_neck_deviation = 30.0


def select_best_side(results):
    keypoints = results[0].keypoints

    # Check if any keypoints were detected at all
    if len(keypoints.xy) == 0:
        # Return default indices if no person is found
        return L_SHOULDER, L_HIP, L_EAR, np.array([0,0])

    confidences = keypoints.conf[0].cpu().numpy()

    # Minimum confidence required for a keypoint to be considered 'visible'
    MIN_CONF = 0.5

    # Helper to calculate average confidence, returning 0 if any point is below MIN_CONF
    def get_side_conf(shoulder, hip, ear):
        if confidences[shoulder] < MIN_CONF or confidences[hip] < MIN_CONF or confidences[ear] < MIN_CONF:
            return 0.0 # Treat as not visible
        return (confidences[shoulder] + confidences[hip] + confidences[ear]) / 3

    # Left Side Confidence
    left_conf = get_side_conf(L_SHOULDER, L_HIP, L_EAR)

    # Right Side Confidence
    right_conf = get_side_conf(R_SHOULDER, R_HIP, R_EAR)

    if right_conf > left_conf:
        # If right side is more confident
        return R_SHOULDER, R_HIP, R_EAR, keypoints.xy[0].cpu().numpy()
    elif left_conf > 0.0:
        # If left side is more confident (or equal, and is visible)
        return L_SHOULDER, L_HIP, L_EAR, keypoints.xy[0].cpu().numpy()
    else:
        # If neither side meets the minimum confidence (entire person is badly detected)
        # Fall back to the left side but the system should indicate BAD POSTURE due to low confidence
        return L_SHOULDER, L_HIP, L_EAR, keypoints.xy[0].cpu().numpy()


def main():
    cap = cv2.VideoCapture(0)

    bad_posture_start_time = None
    required_hold_time = 5.0

    alarm_active = False
    alarm_file = 'alarm.mp3'

    while cap.isOpened():
        success,frame = cap.read()

        if not success:
            break

        results = model.predict(frame,verbose=False)

        is_overall_bad = True  # Assume bad until proven good
        back_deviation = 1000.0 # Default to high deviation
        neck_deviation = 1000.0

        posture_status = "No Person Detected"
        color = (255, 255, 0)

        if len(results[0].keypoints.xy) > 0:

            SHOULDER, HIP, EAR, keypoints = select_best_side(results)

            # Keypoint indices: 5=LShoulder, 6=RShoulder, 11=LHip, 12=RHip, 3=REar

            back_angle = calculate_angle(keypoints,SHOULDER,HIP)
            neck_angle = calculate_angle(keypoints,SHOULDER,EAR)

            if back_angle == 0.0 or neck_angle == 0.0:

              posture_status = 'Status : adjusting the camera'
              color = (255, 100, 0) # Blue-ish Error color
              bad_posture_start_time = None

            else:
                # Actual deviation
               back_deviation = abs(ideal_back_angle[0] - back_angle)
               is_back_bad = back_deviation > max_back_deviation

               # ------ Neck posture logic --------
               neck_deviation = abs(ideal_neck_angle[0] - neck_angle)

               is_neck_bad = neck_deviation >= max_neck_deviation

                # Overall posture
               is_overall_bad = is_neck_bad or is_back_bad

               if is_overall_bad:

                 if bad_posture_start_time is None:
                    bad_posture_start_time = time.time()

                 elapsed_time = time.time() - bad_posture_start_time # Check if the required time has been passed

                 if elapsed_time >= required_hold_time:
                  reason = []
                  if is_back_bad:
                      reason.append(f'Back ({back_deviation:.1f}) deg')
                  if is_neck_bad:
                      reason.append(f'Neck ({neck_deviation:.1f}) deg')

                  posture_status = f'ALARM! ({", ".join(reason)})! Time : {elapsed_time:.2f}s'
                  color = (0,0,255) # Red

                  if not alarm_active:
                      try:
                          threading.Thread(target=playsound,args=(alarm_file,),daemon=True).start()
                          alarm_active = True

                      except Exception as e:
                          print(f'Could not play sound {e}')

                 else:
                    posture_status = f'Warning! Hold Time : {elapsed_time:.1f}s'
                    color = (0,165,255) # Orange

               else:
                bad_posture_start_time = None
                alarm_active = False

                status_text = f'Good posture! Back Deviation: {back_deviation:.2f} deg | Neck : {neck_deviation:.1f} deg'
                posture_status = status_text
                color = (0,255,0) # Green



        cv2.putText(frame,posture_status,(50,50),
                    cv2.FONT_HERSHEY_COMPLEX,1,color,2,cv2.LINE_AA)

        cv2.imshow('Live Posture corrector',frame)

        key = cv2.waitKey(1) & 0xFF

        # Check for 'q' to quit
        if key == ord('q'):
            break

        # Check for 'c' to calibrate
        if key == ord('c'):
            # Check if keypoints are visible before calibrating
            if len(results[0].keypoints.xy) > 0:
                # Need to calculate back_angle and neck_angle inside the keypoint check,
                # but since they are already calculated earlier, we can just use them.

                # Check if the variables are actually available (i.e., keypoints were detected)
                if 'back_angle' in locals():
                    ideal_back_angle[0] = back_angle
                    ideal_neck_angle[0] = neck_angle
                    print(f"\n--- CALIBRATION SUCCESSFUL ---")
                    print(f"New IDEAL_BACK_ANGLE: {ideal_back_angle[0]:.2f}")
                    print(f"New IDEAL_NECK_ANGLE: {ideal_neck_angle[0]:.2f}")



    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
