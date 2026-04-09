"""
api/server.py — Start the Flask REST API server
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from api.routes import create_app

if __name__ == "__main__":
    app = create_app()
    print("\n  Agriculture Mental Health AI — API Server")
    print("  ─────────────────────────────────────────")
    print("  Running at: http://localhost:5000")
    print("  Endpoints:")
    print("    POST /api/assess          — analyze text")
    print("    POST /api/assess/voice    — analyze voice transcript")
    print("    GET  /api/health          — health check")
    print("    GET  /api/languages       — supported languages")
    print("    GET  /api/helplines       — crisis helplines\n")
    app.run(debug=False, host="0.0.0.0", port=5000)
