# Live Human Posture Estimator
This project uses the YOLOv8 Pose Estimation model and OpenCV to monitor a user's posture in real-time. 
It measures the angles of the back (Shoulder-Hip) and neck (Ear-Shoulder) against a user-calibrated ideal posture. 
If a bad posture is held for longer than 5 seconds, it triggers a visual and audio alarm.

✨ Features
Real-time Pose Estimation: Uses a fine-tuned YOLOv8n-pose model.

Dynamic Side Selection: Automatically determines the best visible side (left or right) for accurate angle measurement.

One-Click Calibration: Allows the user to set their current good posture as the ideal baseline.

Time-Based Alarm: Only triggers an audio/visual alarm if poor posture persists for a set duration (default: 5 seconds).

Neck and Back Monitoring: Tracks deviation for both the back (vertical) and neck (horizontal lean).

⚙️ Prerequisites
You will need Python 3.8+ and access to your local machine's camera.

Clone the Repository:

Bash

git clone https://github.com/YourUsername/YourRepoName.git
cd YourRepoName
Install Dependencies:

Bash

pip install ultralytics opencv-python numpy playsound
Place the Model File:

Ensure your custom-trained model, best.pt, is available.

The corrector.py script currently expects it to be located at the path defined during your training: runs/pose/yolov8n_pose_estimation_check/weights/best.pt

Place the Alarm File:

Ensure an audio file named alarm.mp3 is in the project's root directory.

🚀 Usage
To start the real-time monitoring:

Bash

python corrector.py
🔑 Key Controls
Key	Function	Description
Q	Quit	Closes the application window.
C	Calibrate	CRITICAL! Press this while holding your ideal, straight posture to set the new target angles.

Export to Sheets

📐 Calibration Guide
The system uses the angles you define as the ideal 0 
∘
  deviation point.

Start the application.

Sit up perfectly straight (ideal posture).

Ensure the status is "Good" or "Warning" (meaning the model has tracked you).

Press the C key.

The console will confirm the new ideal angles for the back and neck.

Configuration (Optional)
You can easily adjust the sensitivity by changing the variables at the top of corrector.py:

Variable	Default Value	Description
max_back_deviation	15.0	Max allowable angle (in degrees) for the back before triggering a warning.
max_neck_deviation	30.0	Max allowable angle (in degrees) for the neck.
required_hold_time	5.0	Time (in seconds) the poor posture must be held before the ALARM triggers.
