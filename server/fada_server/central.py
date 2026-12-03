"""The central server app: the common detection API plus the admin site (login, dashboard, samples, training, users...)."""
from fada_common.main import create_app as _create_app
from fada_server.admin import install_admin


def create_app(settings=None, detector=None, *args, **kw):
    """Same arguments as fada_common.main.create_app. The admin pages are only added when `admin.enabled` is true in the config."""
    return _create_app(settings, detector, *args, extend=install_admin, **kw)
