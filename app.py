from flask import Flask, render_template, request, redirect, url_for
from ultralytics import YOLO
import cv2
import os

app = Flask(__name__)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Temporary user storage
users = {}

# Upload folder
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# -----------------------------
# Video Processing Function
# -----------------------------
def process_video(video_path):

    cap = cv2.VideoCapture(video_path)

    max_cars = 0
    frame_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # Process only every 5th frame
        if frame_count % 5 != 0:
            continue

        # Resize frame for faster processing
        frame = cv2.resize(frame, (640, 480))

        results = model(frame, verbose=False)

        car_count = 0

        for r in results:

            for box in r.boxes:

                cls = int(box.cls[0])

                # Car, Bus, Truck
                if cls in [2, 5, 7]:
                    car_count += 1

        max_cars = max(max_cars, car_count)

    cap.release()

    total_slots = 20
    occupied_slots = min(max_cars, total_slots)
    available_slots = total_slots - occupied_slots

    return total_slots, occupied_slots, available_slots


# -----------------------------
# Home
# -----------------------------
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

# -----------------------------
# Signup
# -----------------------------
@app.route('/signup', methods=['GET', 'POST'])
def signup():

    if request.method == 'POST':

        username = request.form['username']
        password = request.form['password']

        users[username] = password

        return redirect(url_for('signin'))

    return render_template('signup.html')


# -----------------------------
# Signin
# -----------------------------
@app.route('/signin', methods=['GET', 'POST'])
def signin():

    if request.method == 'POST':

        username = request.form['username']
        password = request.form['password']

        if username in users and users[username] == password:
            return redirect(url_for('detection'))

        return "Invalid Username or Password"

    return render_template('signin.html')


# -----------------------------
# Detection Page
# -----------------------------
@app.route('/detection')
def detection():
    return render_template('detection.html')


# -----------------------------
# Upload Video
# -----------------------------
@app.route('/upload', methods=['GET', 'POST'])
def upload():

    if request.method == 'POST':

        if 'video' not in request.files:
            return "No video selected"

        file = request.files['video']

        if file.filename == '':
            return "No video selected"

        filepath = os.path.join(
            app.config['UPLOAD_FOLDER'],
            file.filename
        )

        file.save(filepath)

        # Process uploaded video
        total, occupied, available = process_video(filepath)

        return render_template(
            'result.html',
            total=total,
            occupied=occupied,
            available=available
        )

    return render_template('upload.html')


# -----------------------------
# Run App
# -----------------------------
if __name__ == '__main__':
    app.run(debug=True)