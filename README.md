# FaceAttend v4 — Face Recognition Attendance System

Dual-role attendance platform: **Admin** controls live sessions & reports, **FA** registers students with face capture. IP camera support, Federated Learning, rich analytics.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open: http://localhost:5000

| Role  | Username | Password |
|-------|----------|----------|
| Admin | admin    | admin123 |
| FA    | fa1      | fa123    |

## Structure

```
face_attendance/
├── app.py
├── backend/server.py          ← All Flask routes
├── database/db.py             ← SQLite: users, students, attendance, cameras
├── federated/__init__.py      ← FedAvg implementation
├── utils/face_utils.py        ← Face recognition (cached, optimized)
└── frontend/
    ├── templates/
    │   ├── login.html         ← Dual-role login
    │   ├── admin/             ← Dashboard, Live, Reports, Federated, Users
    │   └── fa/                ← Register students, capture faces
    └── static/css/main.css    ← Clean academic UI
```

## Roles

**Admin** (`/admin`):
- Dashboard with KPI cards and charts
- Live Attendance with IP camera URL input
- Reports with 5 chart types + CSV export
- Federated AI panel
- User management (create/delete FA accounts)

**FA** (`/fa`):
- Overview of students
- Add student → camera opens → capture face → done
- Mobile capture link for student self-registration

## IP Camera Setup

1. Install **IP Webcam** app on Android phone
2. Tap "Start Server" — note the URL (e.g. `http://192.168.1.5:8080`)
3. In Live Attendance: paste URL as `http://192.168.1.5:8080/video`
4. Click 💾 Save → camera saved for that class permanently

## Face Registration Flow

**Option A — FA captures (on same device):**
1. FA logs in → Add Student → fill form → camera opens → take photo

**Option B — Student captures (mobile link):**
1. FA fills form → clicks Add Student
2. Copies the capture link → shares via WhatsApp/email
3. Student opens link on phone → takes selfie → submits

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `face_recognition` install fails | `pip install cmake && pip install dlib && pip install face-recognition` |
| No face detected | Good lighting + face camera directly + tolerance: change 0.55→0.65 in face_utils.py |
| Camera not opening | Try `VideoCapture(1)` instead of `VideoCapture(0)` |
| Debug info | Visit `http://localhost:5000/api/debug/check` |
