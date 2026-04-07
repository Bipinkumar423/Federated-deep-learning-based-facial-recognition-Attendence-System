"""
FaceAttend v5 — Entry Point
Run: python app.py
Admin : admin / admin123
FA    : fa1   / fa123
Debug : http://localhost:5000/api/debug
"""
from backend.server import create_app

if __name__ == '__main__':
    app = create_app()
    print("\n" + "="*55)
    print("  FaceAttend v5  →  http://localhost:5000")
    print("  Admin : admin / admin123")
    print("  FA    : fa1   / fa123")
    print("  Debug : /api/debug")
    print("="*55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
