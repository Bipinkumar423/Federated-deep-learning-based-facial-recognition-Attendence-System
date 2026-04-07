"""
LIVE ATTENDANCE MODULE
Standalone script to run a webcam attendance session from the terminal.
Usage: python live_attendance/run_attendance.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
from database.db import (
    init_db, get_students_by_dept_slot_subject,
    mark_attendance, DEPARTMENTS, SLOTS, SUBJECTS
)
from utils.face_utils import recognise_faces_in_frame, draw_results_on_frame


def pick_option(prompt, options):
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    while True:
        choice = input("Enter number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        print("  Invalid choice. Try again.")


def run():
    init_db()
    print("\n" + "="*55)
    print("  FACE RECOGNITION ATTENDANCE SYSTEM — CLI Mode")
    print("="*55)

    department = pick_option("Select Department:", DEPARTMENTS)
    slot       = pick_option("Select Slot:", SLOTS)
    subject    = pick_option("Select Subject:", SUBJECTS[slot])

    students = get_students_by_dept_slot_subject(department, slot, subject)
    if not students:
        print(f"\n❌ No registered students found for {department} / {slot} / {subject}")
        return

    print(f"\n✅ Starting attendance for: {department} → {slot} → {subject}")
    print(f"   {len(students)} registered student(s) loaded.")
    print("   Press 'q' to quit.\n")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    marked = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Cannot access camera.")
            break

        results = recognise_faces_in_frame(frame, students)

        for r in results:
            student = r.get('student')
            if student and student['roll_no'] not in marked:
                ok, msg = mark_attendance(
                    student['id'], student['name'], student['roll_no'],
                    department, slot, subject
                )
                if ok:
                    marked.add(student['roll_no'])
                    print(f"  ✅ {msg}")

        frame = draw_results_on_frame(frame, results)

        # HUD overlay
        cv2.putText(frame, f"{department} | {slot} | {subject}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)
        cv2.putText(frame, f"Present: {len(marked)} / {len(students)}",
                    (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)
        cv2.putText(frame, "Press 'q' to quit",
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow('Face Attendance — Live', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n{'='*55}")
    print(f"  Session ended. {len(marked)} student(s) marked present.")
    if marked:
        for roll in marked:
            print(f"    ✅ {roll}")
    print("="*55 + "\n")


if __name__ == '__main__':
    run()
