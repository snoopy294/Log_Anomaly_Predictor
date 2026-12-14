"""WSGI entry point: ``gunicorn -w 1 --threads 8 wsgi:app``.

Importing ``backend`` alone only defines the Flask app; the detector bundle is
loaded by ``load_model_and_config()``, which ``python backend.py`` calls in
``main()``. A WSGI server never runs ``main()``, so serving ``backend:app``
would answer /api/health but refuse every event. This module loads the bundle
once per process at import, then exposes the same app. A bundle that fails
validation raises here, so the worker fails to boot instead of serving.
"""

from backend import app, load_model_and_config

load_model_and_config()

__all__ = ["app"]
