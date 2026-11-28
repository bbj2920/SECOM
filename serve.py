"""Start the dashboard + API:  python serve.py  →  http://127.0.0.1:5000"""
import argparse

from app import create_app

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    create_app().run(host=args.host, 
                     port=args.port, 
                     threaded=True, debug=True)
