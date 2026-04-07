"""
BACKEND SERVER v5
- IP camera: grabs /shot.jpg from Android IP Webcam app
- Multi-face detection
- Data delete endpoints (attendance, students)
- Admin student list with filters
"""
import os, base64, threading, time
from datetime import datetime
import cv2, numpy as np
from flask import (Flask, render_template, request, jsonify,
                   Response, session, redirect, url_for)
from flask_cors import CORS
from dotenv import load_dotenv

from database.db import (
    init_db, verify_user, get_all_users, add_user, delete_user,
    add_student, get_student_by_id, update_face_path,
    get_all_students, get_students_by_class, delete_student,
    mark_attendance, delete_attendance, delete_attendance_bulk,
    get_attendance, get_attendance_summary,
    upsert_camera, get_camera, get_all_cameras, delete_camera,
    DEPARTMENTS, SLOTS, SUBJECTS
)
from utils.face_utils import (
    recognise_faces_in_frame, save_face_image, encode_face_from_path,
    grab_ip_camera_frame
)
load_dotenv()

_session = {'active':False,'department':None,'slot':None,
            'subject':None,'camera_url':None,'marked_today':[]}

def create_app():
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(__file__),'..','frontend','templates'),
        static_folder  =os.path.join(os.path.dirname(__file__),'..','frontend','static'),
    )
    app.secret_key = os.getenv('FLASK_SECRET_KEY','faceattend_v5_secret')
    CORS(app); init_db()

    # ── Auth decorators ───────────────────────────────────────────────────────
    def require_login(f):
        from functools import wraps
        @wraps(f)
        def w(*a,**k):
            if not session.get('user_id'): return redirect(url_for('login_page'))
            return f(*a,**k)
        return w

    def require_admin(f):
        from functools import wraps
        @wraps(f)
        def w(*a,**k):
            if not session.get('user_id'): return redirect(url_for('login_page'))
            if session.get('role')!='admin': return redirect('/fa')
            return f(*a,**k)
        return w

    def require_fa(f):
        from functools import wraps
        @wraps(f)
        def w(*a,**k):
            if not session.get('user_id'): return redirect(url_for('login_page'))
            if session.get('role')!='fa': return redirect('/admin')
            return f(*a,**k)
        return w

    ctx = dict(departments=DEPARTMENTS,slots=SLOTS,subjects=SUBJECTS)

    # ── Auth pages ────────────────────────────────────────────────────────────
    @app.route('/')
    def index():
        if not session.get('user_id'): return redirect('/login')
        return redirect('/admin' if session.get('role')=='admin' else '/fa')

    @app.route('/login')
    def login_page():
        if session.get('user_id'):
            return redirect('/admin' if session.get('role')=='admin' else '/fa')
        return render_template('login.html')

    @app.route('/api/login', methods=['POST'])
    def api_login():
        d = request.get_json() or {}
        u = verify_user(d.get('username',''), d.get('password',''))
        if not u: return jsonify({'success':False,'message':'Invalid credentials'}), 401
        session.permanent = True
        session.update({'user_id':u['id'],'username':u['username'],
                        'role':u['role'],'full_name':u['full_name']})
        return jsonify({'success':True,'role':u['role'],
                        'redirect':'/admin' if u['role']=='admin' else '/fa'})

    @app.route('/logout')
    def logout():
        session.clear(); return redirect('/login')

    # ── Admin pages ───────────────────────────────────────────────────────────
    @app.route('/admin')
    @require_admin
    def admin_dashboard():
        return render_template('admin/dashboard.html',
                               summary=get_attendance_summary(),
                               students=get_all_students(),
                               user=session, **ctx)

    @app.route('/admin/live')
    @require_admin
    def admin_live():
        return render_template('admin/live.html',
                               cameras=get_all_cameras(),user=session,**ctx)

    @app.route('/admin/reports')
    @require_admin
    def admin_reports():
        dept=request.args.get('department')
        slot=request.args.get('slot')
        subj=request.args.get('subject')
        date=request.args.get('date')
        records=get_attendance(dept,slot,subj,date)
        return render_template('admin/reports.html',records=records,
                               selected=dict(department=dept,slot=slot,subject=subj,date=date),
                               user=session,**ctx)

    @app.route('/admin/students')
    @require_admin
    def admin_students():
        students=get_all_students()
        return render_template('admin/students.html',
                               students=students,user=session,**ctx)

    @app.route('/admin/federated')
    @require_admin
    def admin_federated():
        from federated import get_fed_server
        return render_template('admin/federated.html',
                               fed_state=get_fed_server().to_dict(),user=session,**ctx)

    @app.route('/admin/users')
    @require_admin
    def admin_users():
        return render_template('admin/users.html',
                               users=get_all_users(),user=session,**ctx)

    # ── FA pages ──────────────────────────────────────────────────────────────
    @app.route('/fa')
    @require_fa
    def fa_dashboard():
        return render_template('fa/dashboard.html',
                               students=get_all_students(),user=session,**ctx)

    @app.route('/fa/register')
    @require_fa
    def fa_register():
        return render_template('fa/register.html',user=session,**ctx)

    @app.route('/fa/capture/<int:sid>')
    def fa_capture(sid):
        s = get_student_by_id(sid)
        if not s: return render_template('error.html',message='Student not found.'),404
        if s['registered']: return render_template('error.html',message='Already registered!'),400
        return render_template('fa/capture.html',student=s)

    # ── API: Auth ─────────────────────────────────────────────────────────────
    @app.route('/api/admin/users',methods=['GET'])
    @require_admin
    def api_list_users(): return jsonify(get_all_users())

    @app.route('/api/admin/users',methods=['POST'])
    @require_admin
    def api_create_user():
        d=request.get_json() or {}
        ok,msg=add_user(d.get('username',''),d.get('password',''),
                        d.get('role','fa'),d.get('full_name',''),d.get('dept',''))
        return jsonify({'success':ok,'message':msg}),(200 if ok else 409)

    @app.route('/api/admin/users/<int:uid>',methods=['DELETE'])
    @require_admin
    def api_delete_user(uid):
        if uid==session['user_id']:
            return jsonify({'success':False,'message':"Can't delete yourself"}),400
        delete_user(uid); return jsonify({'success':True})

    # ── API: Students ─────────────────────────────────────────────────────────
    @app.route('/api/students',methods=['GET'])
    @require_login
    def api_students(): return jsonify(get_all_students())

    @app.route('/api/students',methods=['POST'])
    @require_login
    def api_add_student():
        d=request.get_json() or {}
        for f in ['name','roll_no','department','slot','subject']:
            if not d.get(f):
                return jsonify({'success':False,'message':f'Missing: {f}'}),400
        ok,msg,sid=add_student(d['name'],d['roll_no'],d['department'],
                               d['slot'],d['subject'],session.get('username',''))
        if not ok: return jsonify({'success':False,'message':msg}),409
        return jsonify({'success':True,'message':msg,'student_id':sid,
                        'capture_url':f"{request.host_url}fa/capture/{sid}"})

    @app.route('/api/students/<int:sid>',methods=['DELETE'])
    @require_login
    def api_delete_student(sid):
        s=get_student_by_id(sid)
        if s and s.get('face_path') and os.path.exists(s['face_path']):
            try: os.remove(s['face_path'])
            except: pass
        delete_student(sid)
        return jsonify({'success':True,'message':'Student deleted.'})

    @app.route('/api/students/<int:sid>/upload_face', methods=['POST'])
    def api_upload_face(sid):
        try:
            s = get_student_by_id(sid)
            if not s:
                return jsonify({'success': False, 'message': 'Student not found'}), 404
            if s['registered']:
                return jsonify({'success': False, 'message': 'Already registered'}), 400

            # ── Get image bytes ──────────────────────────────────────────────
            img_bytes = None
            if 'photo' in request.files:
                img_bytes = request.files['photo'].read()
            elif request.is_json:
                b64 = request.get_json().get('image_data', '')
                if ',' in b64:
                    b64 = b64.split(',')[1]
                try:
                    img_bytes = base64.b64decode(b64)
                except Exception:
                    return jsonify({'success': False, 'message': 'Invalid image data'}), 400

            if not img_bytes or len(img_bytes) < 1000:
                return jsonify({'success': False, 'message': 'No image received or image too small'}), 400

            # ── Decode and validate ──────────────────────────────────────────
            arr   = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({'success': False, 'message': 'Cannot decode image — try a different photo'}), 400

            print(f"[upload_face] Received image shape={frame.shape} bytes={len(img_bytes)}")

            # ── Save to disk ─────────────────────────────────────────────────
            folder = os.path.join(
                os.path.dirname(__file__), '..', 'student_faces',
                s['department'], s['slot'], s['subject'].replace(' ', '_')
            )
            path = save_face_image(img_bytes, folder, f"{s['roll_no']}.jpg")
            print(f"[upload_face] Saved to: {path}")

            # ── Face encoding (tries 4 strategies including brightness fix) ──
            enc = encode_face_from_path(path)

            if enc is None:
                # Do NOT delete the photo — save it and mark as registered anyway
                # so at least the system has the image even if face_recognition failed.
                # The attendance matching may still work at lower quality.
                # But first tell user clearly what happened.
                if not FR_AVAILABLE:
                    # face_recognition not installed — save image, mark registered
                    update_face_path(sid, path)
                    return jsonify({
                        'success': True,
                        'message': 'Photo saved (face_recognition library not installed — install it for accurate matching)'
                    })

                # face_recognition IS installed but no face found
                try:
                    os.remove(path)
                except Exception:
                    pass
                return jsonify({
                    'success': False,
                    'message': (
                        'No face detected in photo. Please:\n'
                        '• Make sure your face is well-lit (face a window or lamp)\n'
                        '• Look straight at the camera\n'
                        '• Remove glasses/cap\n'
                        '• Move closer to camera'
                    )
                }), 400

            # ── Success ──────────────────────────────────────────────────────
            update_face_path(sid, path)
            print(f"[upload_face] ✅ {s['name']} registered successfully")
            return jsonify({'success': True, 'message': f"Registered successfully!"})

        except Exception as e:
            print(f"[upload_face] ❌ Unexpected error: {e}")
            import traceback; traceback.print_exc()
            return jsonify({'success': False, 'message': f'Server error: {str(e)}'}), 500

    # ── API: Cameras ──────────────────────────────────────────────────────────
    @app.route('/api/cameras',methods=['GET'])
    @require_admin
    def api_cameras(): return jsonify(get_all_cameras())

    @app.route('/api/cameras',methods=['POST'])
    @require_admin
    def api_save_camera():
        d=request.get_json() or {}
        upsert_camera(d.get('label','Camera'),d['department'],d['slot'],d['subject'],d['url'])
        return jsonify({'success':True})

    @app.route('/api/cameras/<int:cid>',methods=['DELETE'])
    @require_admin
    def api_delete_camera(cid):
        delete_camera(cid); return jsonify({'success':True})

    @app.route('/api/cameras/lookup')
    def api_camera_lookup():
        cam=get_camera(request.args.get('department'),
                       request.args.get('slot'),request.args.get('subject'))
        return jsonify(cam or {})

    # ── API: Attendance session ───────────────────────────────────────────────
    @app.route('/api/attendance/start',methods=['POST'])
    @require_admin
    def api_att_start():
        d=request.get_json() or {}
        dept=d.get('department'); slot=d.get('slot')
        subj=d.get('subject');   cam_url=d.get('camera_url','').strip()
        if not (dept and slot and subj):
            return jsonify({'success':False,'message':'dept/slot/subject required'}),400
        students=get_students_by_class(dept,slot,subj)
        if not students:
            return jsonify({'success':False,
                            'message':f'No registered students for {dept}/{slot}/{subj}'}),404
        _session.update({'active':True,'department':dept,'slot':slot,
                         'subject':subj,'camera_url':cam_url or None,'marked_today':[]})
        return jsonify({'success':True,'total_students':len(students),
                        'message':f'Session started — {len(students)} students',
                        'has_ip_cam':bool(cam_url)})

    @app.route('/api/attendance/stop',methods=['POST'])
    @require_admin
    def api_att_stop():
        _session['active']=False
        # Release IP camera VideoCapture so it doesn't hold the connection
        try:
            from utils.face_utils import release_ip_camera
            release_ip_camera()
        except Exception:
            pass
        return jsonify({'success':True,'marked':len(_session['marked_today'])})

    @app.route('/api/attendance/status')
    def api_att_status(): return jsonify(_session)

    @app.route('/api/attendance/records')
    @require_login
    def api_att_records():
        return jsonify(get_attendance(request.args.get('department'),
                                      request.args.get('slot'),
                                      request.args.get('subject'),
                                      request.args.get('date')))

    # ── API: Delete attendance ────────────────────────────────────────────────
    @app.route('/api/attendance/<int:att_id>',methods=['DELETE'])
    @require_admin
    def api_delete_att(att_id):
        delete_attendance(att_id)
        return jsonify({'success':True,'message':'Record deleted.'})

    @app.route('/api/attendance/bulk_delete',methods=['POST'])
    @require_admin
    def api_bulk_delete():
        d=request.get_json() or {}
        delete_attendance_bulk(d.get('department'),d.get('slot'),
                               d.get('subject'),d.get('date'))
        return jsonify({'success':True,'message':'Records deleted.'})

    # ── API: Process frame (multi-face, robust) ───────────────────────────────
    @app.route('/api/attendance/process_frame', methods=['POST'])
    def api_process_frame():
        try:
            if not _session['active']:
                return jsonify({'success': False, 'boxes': [], 'newly_marked': [],
                                'error': 'No active session'})

            dept    = _session['department']
            slot    = _session['slot']
            subj    = _session['subject']
            cam_url = _session.get('camera_url')

            frame = None
            using_ip_cam = False

            # Priority 1: IP camera — either explicit ip_cam_mode flag (JSON) or cam_url set in session
            if cam_url:
                try:
                    frame = grab_ip_camera_frame(cam_url)
                    if frame is not None:
                        using_ip_cam = True
                except Exception as e:
                    print(f"[process_frame] IP cam error: {e} — falling back to browser webcam")

            # Priority 2: frame sent from browser webcam
            # (only used when no IP cam URL set)
            if frame is None and not cam_url and 'frame' in request.files:
                try:
                    raw = request.files['frame'].read()
                    if len(raw) > 500:
                        arr   = np.frombuffer(raw, np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            print("[process_frame] Using browser webcam frame")
                except Exception as e:
                    print(f"[process_frame] Frame decode error: {e}")

            if frame is None:
                return jsonify({'success': True, 'boxes': [], 'newly_marked': [],
                                'total_present': len(_session['marked_today']),
                                'note': 'No frame received'})

            # Load students
            students = get_students_by_class(dept, slot, subj)
            if not students:
                return jsonify({'success': False, 'boxes': [], 'newly_marked': [],
                                'error': f'No registered students for {dept}/{slot}/{subj}'})

            # ── Face recognition ──────────────────────────────────────────────
            try:
                results = recognise_faces_in_frame(frame, students, tolerance=0.58)
            except Exception as e:
                print(f"[process_frame] recognition error: {e}")
                import traceback; traceback.print_exc()
                return jsonify({'success': True, 'boxes': [], 'newly_marked': [],
                                'total_present': len(_session['marked_today']),
                                'error': f'Recognition error: {e}'})

            # ── Mark attendance ───────────────────────────────────────────────
            boxes        = []
            newly_marked = []

            for r in results:
                s             = r.get('student')
                t, ri, b, l   = r['location']

                if s:
                    matched = True
                    name    = s['name']
                    roll    = s['roll_no']
                    if roll not in _session['marked_today']:
                        try:
                            ok, msg = mark_attendance(s['id'], name, roll, dept, slot, subj)
                            if ok:
                                _session['marked_today'].append(roll)
                                newly_marked.append({'name': name, 'roll_no': roll})
                                print(f"[process_frame] ✅ Marked: {name}")
                            else:
                                print(f"[process_frame] Already marked: {msg}")
                        except Exception as e:
                            print(f"[process_frame] mark error: {e}")
                else:
                    matched = False
                    name    = 'Unknown'
                    roll    = ''

                boxes.append({
                    'top': t, 'right': ri, 'bottom': b, 'left': l,
                    'name': name, 'roll_no': roll, 'matched': matched
                })

            return jsonify({
                'success':       True,
                'boxes':         boxes,
                'newly_marked':  newly_marked,
                'total_present': len(_session['marked_today']),
            })

        except Exception as e:
            print(f"[process_frame] ❌ Unexpected error: {e}")
            import traceback; traceback.print_exc()
            return jsonify({'success': True, 'boxes': [], 'newly_marked': [],
                            'total_present': len(_session.get('marked_today', [])),
                            'error': str(e)})

    # ── IP Camera MJPEG proxy ─────────────────────────────────────────────────
    @app.route('/api/camera_proxy')
    def api_camera_proxy():
        """Proxies IP Webcam MJPEG stream to browser (avoids CORS)."""
        url=request.args.get('url','')
        if not url: return 'No URL',400
        import urllib.request
        def gen():
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
                with urllib.request.urlopen(req,timeout=8) as r:
                    while True:
                        chunk=r.read(4096)
                        if not chunk: break
                        yield chunk
            except Exception as e:
                print(f"[proxy] {e}")
        return Response(gen(),mimetype='multipart/x-mixed-replace; boundary=frame')

    # ── Debug ─────────────────────────────────────────────────────────────────
    @app.route('/api/debug')
    def api_debug():
        from utils.face_utils import FR_AVAILABLE
        students=get_all_students()
        return jsonify({'fr_available':FR_AVAILABLE,'session':_session,
                        'students':[{'name':s['name'],'roll':s['roll_no'],
                                     'registered':bool(s['registered']),
                                     'file_ok':bool(s.get('face_path') and
                                                    os.path.exists(s['face_path']))}
                                    for s in students]})

    # ── Federated API ─────────────────────────────────────────────────────────
    @app.route('/api/federated/state')
    @require_admin
    def api_fed_state():
        from federated import get_fed_server
        return jsonify(get_fed_server().to_dict())

    @app.route('/api/federated/train',methods=['POST'])
    @require_admin
    def api_fed_train():
        from federated import get_fed_server
        dept=(request.get_json() or {}).get('department')
        srv=get_fed_server()
        if dept not in srv.nodes:
            return jsonify({'success':False,'message':'Invalid dept'}),400
        threading.Thread(target=srv.nodes[dept].train_local,
                         kwargs={'epochs':3},daemon=True).start()
        return jsonify({'success':True})

    @app.route('/api/federated/aggregate',methods=['POST'])
    @require_admin
    def api_fed_agg():
        from federated import get_fed_server
        ok=get_fed_server().run_round(apply_dp=True,dp_epsilon=1.0)
        return jsonify({'success':ok})

    @app.route('/api/federated/log')
    @require_admin
    def api_fed_log():
        from federated import get_fed_server
        s=get_fed_server()
        return jsonify({'log':s._log[-30:],'round':s.round_number,
                        'global_accuracy':s.global_accuracy,'is_running':s._running})

    @app.route('/api/federated/reset',methods=['POST'])
    @require_admin
    def api_fed_reset():
        import federated as fm; fm._server_instance=None
        return jsonify({'success':True})

    return app
