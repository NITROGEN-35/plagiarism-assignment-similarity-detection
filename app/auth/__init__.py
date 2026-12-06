from flask import Blueprint

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")

from . import routes as _routes
from .decorators import (
    can_access_check,
    can_access_document,
    enforce_check_ownership,
    enforce_document_ownership,
    get_current_user,
    login_required,
    role_required,
)

__all__ = [
    "auth_bp",
    "can_access_check",
    "can_access_document",
    "enforce_check_ownership",
    "enforce_document_ownership",
    "get_current_user",
    "login_required",
    "role_required",
]