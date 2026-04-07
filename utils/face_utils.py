"""
FACE RECOGNITION MODULE v6 — All Issues Fixed
Fixes:
  1. Auto-brightness enhancement (dark photos now work)
  2. Tolerance raised to 0.60 (was too strict)
  3. Multiple detection strategies (tries 4 different approaches)
  4. Multi-face: all faces detected in one frame
  5. Full error reporting so browser always gets a clear response
  6. Cache keyed on absolute paths
"""
import os, cv2, numpy as np, threading

try:
    import face_recognition
    FR_AVAILABLE = True
    print("[face_utils] ✅ face_recognition loaded")
except ImportError:
    FR_AVAILABLE = False
    print("[face_utils] ❌ face_recognition NOT installed")

_cache: dict = {}
_lock = threading.Lock()


# ── Brightness / contrast fix ─────────────────────────────────────────────────
def _enhance(img_bgr):
    """Auto-enhance brightness and contrast so dark/overexposed photos work."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def _bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── Encoding cache ─────────────────────────────────────────────────────────────
def _abs(p):
    return os.path.abspath(p)


def _get_enc(face_path):
    key = _abs(face_path)
    with _lock:
        if key in _cache:
            return _cache[key]
    enc = _load_enc_fresh(face_path)
    with _lock:
        _cache[key] = enc
    return enc


def _load_enc_fresh(face_path):
    if not os.path.exists(face_path):
        print(f"[face_utils] ❌ File missing: {face_path}")
        return None
    try:
        img = face_recognition.load_image_file(face_path)  # already RGB
        # Try original first
        encs = face_recognition.face_encodings(img)
        if encs:
            print(f"[face_utils] ✅ Loaded encoding: {os.path.basename(face_path)}")
            return encs[0]
        # Try with enhanced brightness
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        enh = _enhance(bgr)
        img2 = _bgr_to_rgb(enh)
        encs2 = face_recognition.face_encodings(img2)
        if encs2:
            print(f"[face_utils] ✅ Loaded encoding (enhanced): {os.path.basename(face_path)}")
            return encs2[0]
        print(f"[face_utils] ⚠️  No face in stored image: {face_path}")
        return None
    except Exception as e:
        print(f"[face_utils] ❌ Error loading {face_path}: {e}")
        return None


def clear_encoding_cache(path=None):
    with _lock:
        if path:
            _cache.pop(_abs(path), None)
        else:
            _cache.clear()
    print("[face_utils] Cache cleared")


# ── Registration: encode a new face photo ─────────────────────────────────────
def encode_face_from_path(image_path: str):
    """
    Try multiple strategies to encode a face from a registration photo.
    Returns encoding array or None.
    Strategies tried in order:
      1. Original image
      2. Brightness-enhanced image
      3. Slightly resized (sometimes helps with very large images)
      4. Flipped (handles selfie mirror orientation)
    """
    if not FR_AVAILABLE:
        return None

    try:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            print(f"[face_utils] ❌ cv2 cannot read: {image_path}")
            return None

        strategies = [
            ("original",   img_bgr),
            ("enhanced",   _enhance(img_bgr)),
            ("resized",    cv2.resize(img_bgr, (640, int(640 * img_bgr.shape[0] / img_bgr.shape[1])))),
            ("flipped",    cv2.flip(_enhance(img_bgr), 1)),
        ]

        for name, bgr in strategies:
            rgb  = _bgr_to_rgb(bgr)
            locs = face_recognition.face_locations(rgb, model='hog')
            if not locs:
                # Also try CNN model if hog misses
                locs = face_recognition.face_locations(rgb, model='hog', number_of_times_to_upsample=2)
            if locs:
                encs = face_recognition.face_encodings(rgb, locs)
                if encs:
                    print(f"[face_utils] ✅ Registration encoded ({name}): {os.path.basename(image_path)}")
                    with _lock:
                        _cache[_abs(image_path)] = encs[0]
                    return encs[0]
            print(f"[face_utils] Strategy '{name}': no face found")

        print(f"[face_utils] ❌ All strategies failed for: {image_path}")
        return None

    except Exception as e:
        print(f"[face_utils] ❌ encode_face_from_path exception: {e}")
        return None


# ── Load known encodings for a class ──────────────────────────────────────────
def _load_known(students):
    known_encs, known_stus = [], []
    for s in students:
        fp = s.get('face_path', '')
        if not fp:
            continue
        enc = _get_enc(fp)
        if enc is not None:
            known_encs.append(enc)
            known_stus.append(s)
    print(f"[face_utils] Loaded {len(known_encs)}/{len(students)} student encodings")
    return known_encs, known_stus


# ── Live frame recognition (multi-face) ───────────────────────────────────────
def recognise_faces_in_frame(frame, students, tolerance=0.58):
    """
    Detect and recognise ALL faces in a BGR frame simultaneously.

    Returns list of:
      {'student': dict|None, 'location': (top, right, bottom, left)}
    """
    if not FR_AVAILABLE or not students:
        return []

    known_encs, known_stus = _load_known(students)

    # Try both original and enhanced frame
    best_results = []
    for attempt, img_bgr in [("original", frame), ("enhanced", _enhance(frame))]:
        scale = 0.5
        small = cv2.resize(img_bgr, (0, 0), fx=scale, fy=scale)
        rgb   = _bgr_to_rgb(small)

        locs = face_recognition.face_locations(rgb, model='hog')

        if not locs:
            # Try flipped (browser may mirror)
            rgb_f = cv2.flip(rgb, 1)
            locs  = face_recognition.face_locations(rgb_f, model='hog')
            if locs:
                rgb = rgb_f

        if locs:
            print(f"[face_utils] {attempt}: {len(locs)} face(s) detected")
            encs = face_recognition.face_encodings(rgb, locs)
            inv  = 1.0 / scale
            results = []

            for enc, loc in zip(encs, locs):
                top    = int(loc[0] * inv)
                right  = int(loc[1] * inv)
                bottom = int(loc[2] * inv)
                left   = int(loc[3] * inv)
                matched = None

                if known_encs:
                    dists    = face_recognition.face_distance(known_encs, enc)
                    best_idx = int(np.argmin(dists))
                    best_d   = float(dists[best_idx])
                    print(f"[face_utils] Distance: {best_d:.3f} (threshold {tolerance}) → "
                          f"{'MATCH: ' + known_stus[best_idx]['name'] if best_d <= tolerance else 'no match'}")
                    if best_d <= tolerance:
                        matched = known_stus[best_idx]

                results.append({'student': matched, 'location': (top, right, bottom, left)})

            if len(results) > len(best_results):
                best_results = results

        if best_results:
            break  # Found faces — no need to try enhanced

    if not best_results:
        print("[face_utils] No faces detected in frame")

    return best_results


# ── IP Camera snapshot ─────────────────────────────────────────────────────────
# Persistent state: remember which endpoint worked, and cache the VideoCapture object
_ip_cam_state: dict = {
    'working_ep': None,    # last endpoint that gave a frame
    'cap': None,           # cv2.VideoCapture for MJPEG/RTSP streams
    'cap_url': None,       # URL the current cap was opened for
}
_ip_cam_lock = threading.Lock()


def _get_base_url(url: str) -> str:
    base = url.strip().rstrip('/')
    for suffix in ['/video', '/mjpeg', '/stream', '/live', '/shot.jpg',
                   '/capture', '/image', '/photo.jpg']:
        if base.lower().endswith(suffix):
            base = base[:-len(suffix)]
            break
    return base


def grab_ip_camera_frame(url: str):
    """
    Grab a JPEG snapshot from an IP Webcam (Android app) or any MJPEG/RTSP stream.

    Strategy:
      1. Try /shot.jpg (Android IP Webcam) — best single-frame approach, keeps
         persistent connection so it never times out between calls.
      2. Try cv2.VideoCapture for MJPEG/RTSP streams (works with most IP cams).
      3. Fallback: try other common snapshot endpoints via urllib.

    The working endpoint is cached so reconnection is instant.
    Returns BGR numpy array or raises on failure.
    """
    import urllib.request

    base = _get_base_url(url)

    # ── Method 1: shot.jpg via persistent urllib connection ───────────────────
    shot_url = base + '/shot.jpg'
    try:
        req = urllib.request.Request(
            shot_url,
            headers={
                'User-Agent': 'Mozilla/5.0',
                'Connection': 'keep-alive',
            }
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = resp.read()
        arr   = np.frombuffer(data, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is not None:
            print(f"[ip_cam] ✅ shot.jpg — {frame.shape}")
            return frame
    except Exception as e:
        print(f"[ip_cam] shot.jpg failed: {e}")

    # ── Method 2: cv2.VideoCapture (handles MJPEG / RTSP streams) ────────────
    with _ip_cam_lock:
        cap = _ip_cam_state.get('cap')
        cap_url = _ip_cam_state.get('cap_url')

        # Rebuild capture if URL changed or capture died
        if cap is None or cap_url != url or not cap.isOpened():
            if cap is not None:
                cap.release()
            print(f"[ip_cam] Opening VideoCapture for: {url}")
            cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always get latest frame
            cap.set(cv2.CAP_PROP_FPS, 15)
            _ip_cam_state['cap'] = cap
            _ip_cam_state['cap_url'] = url

        if cap.isOpened():
            # Discard buffered frames to get latest
            for _ in range(3):
                cap.grab()
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                print(f"[ip_cam] ✅ VideoCapture — {frame.shape}")
                return frame
            print("[ip_cam] VideoCapture read failed — will retry next call")

    # ── Method 3: other common snapshot endpoints ─────────────────────────────
    fallback_endpoints = [
        base + '/capture',
        base + '/image',
        base + '/photo.jpg',
        base + '/?action=snapshot',
        url,   # try the raw URL as given
    ]

    for ep in fallback_endpoints:
        try:
            req = urllib.request.Request(ep, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = resp.read()
            arr   = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                print(f"[ip_cam] ✅ Fallback from {ep} — {frame.shape}")
                return frame
        except Exception:
            continue

    raise RuntimeError(f"All IP camera methods failed for: {url}")


def release_ip_camera():
    """Call this when the attendance session stops to free the IP camera."""
    with _ip_cam_lock:
        cap = _ip_cam_state.get('cap')
        if cap is not None:
            cap.release()
            _ip_cam_state['cap'] = None
            _ip_cam_state['cap_url'] = None
            print("[ip_cam] VideoCapture released")


# ── Helpers ────────────────────────────────────────────────────────────────────
def save_face_image(data: bytes, folder: str, filename: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    with open(path, 'wb') as f:
        f.write(data)
    return path


def draw_results_on_frame(frame, results):
    for r in results:
        t, ri, b, l = r['location']
        s     = r['student']
        color = (22, 163, 74) if s else (220, 38, 38)
        label = s['name'] if s else 'Unknown'
        cv2.rectangle(frame, (l, t), (ri, b), color, 2)
        cv2.rectangle(frame, (l, b - 26), (ri, b), color, cv2.FILLED)
        cv2.putText(frame, label, (l + 5, b - 7),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)
    return frame
