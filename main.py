import cv2
import face_recognition
import sqlite3
import numpy as np
from datetime import datetime

# ---------------- CREATE DATABASE AND TABLES ----------------
def create_database():
    conn = sqlite3.connect("face_data.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            roll_no TEXT NOT NULL,
            dob TEXT NOT NULL,
            face_encoding BLOB NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()

# ---------------- REGISTER NEW USER ----------------
def register_user(name, roll_no, dob, face_encoding):
    conn = sqlite3.connect("face_data.db")
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO users (name, roll_no, dob, face_encoding)
        VALUES (?, ?, ?, ?)
    """, (name, roll_no, dob, face_encoding.tobytes()))
    conn.commit()
    conn.close()

# ---------------- FETCH ALL USERS ----------------
def get_all_users():
    conn = sqlite3.connect("face_data.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, roll_no, dob, face_encoding FROM users")
    users = cursor.fetchall()
    conn.close()
    return [(uid, name, roll, dob, np.frombuffer(encoding, dtype=np.float64))
            for uid, name, roll, dob, encoding in users]

# ---------------- GET LAST ATTENDANCE TIME ----------------
def get_last_attendance_time(user_id):
    conn = sqlite3.connect("face_data.db")
    cursor = conn.cursor()
    cursor.execute("""
        SELECT time FROM attendance 
        WHERE user_id = ? 
        ORDER BY date DESC, time DESC 
        LIMIT 1
    """, (user_id,))
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else None

# ---------------- MARK ATTENDANCE ----------------
def mark_attendance(user_id):
    conn = sqlite3.connect("face_data.db")
    cursor = conn.cursor()

    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    cursor.execute("SELECT * FROM attendance WHERE user_id=? AND date=?", (user_id, today))
    if cursor.fetchone() is None:
        cursor.execute("""
            INSERT INTO attendance (user_id, date, time, status)
            VALUES (?, ?, ?, ?)
        """, (user_id, today, current_time, "Present"))
        conn.commit()
        print(f"[INFO] Attendance marked for User ID {user_id} at {current_time}")
    else:
        print(f"[INFO] User ID {user_id} already marked Present today.")

    conn.close()

# ---------------- MAIN RECOGNITION WITH TOGGLE ----------------
def start_recognition():
    create_database()
    known_users = get_all_users()
    known_face_encodings = [user[4] for user in known_users]
    known_user_ids = [user[0] for user in known_users]
    known_user_names = [user[1] for user in known_users]

    attendance_toggle = {}  # Stores whether attendance for user is already marked in this session

    cap = cv2.VideoCapture(0)
    print("[INFO] Starting camera... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        current_detected_users = []  # Track who is seen this frame

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"
            user_id = None
            last_time = None

            if True in matches:
                match_index = matches.index(True)
                name = known_user_names[match_index]
                user_id = known_user_ids[match_index]
                current_detected_users.append(user_id)

                if not attendance_toggle.get(user_id, False):
                    last_time = get_last_attendance_time(user_id)
                    mark_attendance(user_id)
                    attendance_toggle[user_id] = True  # Toggle ON

            else:
                print("[INFO] New face detected! Please register.")
                new_name = input("Enter Name: ")
                new_roll = input("Enter Roll No: ")
                new_dob = input("Enter Date of Birth (YYYY-MM-DD): ")
                register_user(new_name, new_roll, new_dob, face_encoding)
                known_users = get_all_users()
                known_face_encodings.append(face_encoding)
                known_user_ids.append(known_users[-1][0])
                known_user_names.append(new_name)

            # Draw rectangle
            top, right, bottom, left = [v * 4 for v in face_location]
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            current_time_str = datetime.now().strftime("%H:%M:%S")
            cv2.putText(frame, f"Now: {current_time_str}", (left, top - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if last_time:
                cv2.putText(frame, f"Last: {last_time}", (left, bottom + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Reset toggle for users not detected anymore
        for uid in list(attendance_toggle.keys()):
            if uid not in current_detected_users:
                attendance_toggle[uid] = False

        cv2.imshow("Face Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------- RUN SYSTEM ----------------
if __name__ == "__main__":
    start_recognition()
