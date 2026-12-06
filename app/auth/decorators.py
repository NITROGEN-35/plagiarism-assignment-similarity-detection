from functools import wraps

from flask import abort, current_app, jsonify, session

from app.db import transaction


VALID_ROLES = {"student", "instructor"}


def get_current_user():
    """Load the active user from the database; session role is not authoritative."""
    user_id = session.get("user_id")
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id < 1:
        session.clear()
        return None

    with transaction() as cursor:
        cursor.execute(
            """
            SELECT id, full_name, role, is_active
            FROM users
            WHERE id = %s
            """,
            (user_id,),
        )
        user = cursor.fetchone()

    if not user or not user["is_active"]:
        session.clear()
        return None

    safe_user = {
        "user_id": user["id"],
        "role": user["role"],
        "full_name": user["full_name"],
    }

    if (
        set(session.keys()) != set(safe_user)
        or any(session.get(key) != value for key, value in safe_user.items())
    ):
        session.clear()
        session.update(safe_user)

    return safe_user


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if get_current_user() is None:
            return jsonify(error="Authentication required."), 401
        return current_app.ensure_sync(view)(*args, **kwargs)

    return wrapped


def role_required(*roles):
    if not roles or any(role not in VALID_ROLES for role in roles):
        raise ValueError("Specify one or more valid roles.")

    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            user = get_current_user()
            if user is None:
                return jsonify(error="Authentication required."), 401
            if user["role"] not in roles:
                return jsonify(error="Forbidden."), 403
            return current_app.ensure_sync(view)(*args, **kwargs)

        return wrapped

    return decorator


def _authenticated_user():
    user = get_current_user()
    if user is None:
        abort(401)
    return user


def can_access_document(document_id):
    user = _authenticated_user()

    with transaction() as cursor:
        cursor.execute(
            "SELECT uploaded_by FROM documents WHERE id = %s",
            (document_id,),
        )
        document = cursor.fetchone()

    if document is None:
        abort(404)

    return (
        user["role"] == "instructor"
        or document["uploaded_by"] == user["user_id"]
    )


def enforce_document_ownership(document_id):
    if not can_access_document(document_id):
        abort(403)


def can_access_check(check_id):
    user = _authenticated_user()

    with transaction() as cursor:
        cursor.execute(
            "SELECT initiated_by FROM checks WHERE id = %s",
            (check_id,),
        )
        check = cursor.fetchone()

    if check is None:
        abort(404)

    return (
        user["role"] == "instructor"
        or check["initiated_by"] == user["user_id"]
    )


def enforce_check_ownership(check_id):
    if not can_access_check(check_id):
        abort(403)