"""Flask application factory."""
from functools import lru_cache
from pathlib import Path

from flask import Flask, Response, jsonify

import config


@lru_cache(maxsize=1)
def _plotly_js() -> str:
    # Serve the plotly.js bundled with plotly.py so browser and Python versions always match
    # and the dashboard works offline.
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


def create_app(db_path: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["DB_PATH"] = Path(db_path or config.DB_PATH)
    app.json.sort_keys = False

    from app import services
    from app.api import bp as api_bp
    from app.pages import bp as pages_bp

    app.register_blueprint(api_bp)
    app.register_blueprint(pages_bp)
    app.teardown_appcontext(services.close_conn)

    @app.get("/vendor/plotly.js")
    def plotly_js():
        return Response(_plotly_js(), mimetype="application/javascript",
                        headers={"Cache-Control": "max-age=86400"})

    @app.errorhandler(services.NotIngested)
    def not_ingested(e):
        return jsonify(error="No data ingested yet. POST /api/ingest first."), 409

    @app.errorhandler(services.NotStaged)
    def not_staged(e):
        return jsonify(error="No file is loaded for review. Choose a file and run ingestion."), 409

    @app.errorhandler(services.BadRequest)
    def bad_request(e):
        return jsonify(error=str(e)), 400

    return app
