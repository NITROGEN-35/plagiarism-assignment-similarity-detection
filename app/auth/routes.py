import re
import json

from flask import jsonify, request, session
from mysql.connector import IntegrityError, errorcode
from werkzeug.security import check_password_hash, generate_password_hash

from app.db import transaction
from . import auth_bp
from .decorators import get_current_user, login_required


EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def _request_data():
    if request.is_json:
        data = request.get_json(silent=True)
        if isinstance(data, dict):
            return data
        raw = request.get_data(as_text=True)
        if raw:
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                return None
        return None
    if request.form:
        return request.form.to_dict()
    return None


def _normalize_email(value):
    if not isinstance(value, str):
        return None

    email = value.strip().lower()
    if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
        return None

    return email


@auth_bp.post("/signup")
def signup():
    data = _request_data()
    if data is None:
        return jsonify(error="Expected form or JSON data."), 400

    full_name = data.get("full_name")
    email = _normalize_email(data.get("email"))
    password = data.get("password")

    if not isinstance(full_name, str):
        return jsonify(error="Full name is required."), 400
    full_name = full_name.strip()
    if not full_name or len(full_name) > 150:
        return jsonify(error="Full name must be between 1 and 150 characters."), 400
    if email is None:
        return jsonify(error="A valid email address is required."), 400
    if not isinstance(password, str) or not 8 <= len(password) <= 1024:
        return jsonify(error="Password must be between 8 and 1024 characters."), 400

    password_hash = generate_password_hash(password)

    try:
        with transaction() as cursor:
            cursor.execute(
                "SELECT id FROM users WHERE email = %s",
                (email,),
            )
            if cursor.fetchone():
                return jsonify(error="An account with that email already exists."), 409

            cursor.execute(
                """
                INSERT INTO users (
                    full_name,
                    email,
                    password_hash,
                    role,
                    is_active
                )
                VALUES (%s, %s, %s, 'student', TRUE)
                """,
                (full_name, email, password_hash),
            )
            user_id = cursor.lastrowid
    except IntegrityError as exc:
        if exc.errno == errorcode.ER_DUP_ENTRY:
            return jsonify(error="An account with that email already exists."), 409
        raise

    return jsonify(
        user={"user_id": user_id, "role": "student", "full_name": full_name}
    ), 201


@auth_bp.post("/login")
def login():
    data = _request_data()
    if data is None:
        return jsonify(error="Expected form or JSON data."), 400

    email = _normalize_email(data.get("email"))
    password = data.get("password")

    # Discard stale authentication state, even when this login attempt fails.
    session.clear()

    if email is None or not isinstance(password, str):
        return jsonify(error="Invalid email or password."), 401

    with transaction() as cursor:
        cursor.execute(
            """
            SELECT id, full_name, password_hash, role, is_active
            FROM users
            WHERE email = %s
            """,
            (email,),
        )
        user = cursor.fetchone()

    if (
        user is None
        or not user["is_active"]
        or not check_password_hash(user["password_hash"], password)
    ):
        return jsonify(error="Invalid email or password."), 401

    session.clear()
    session.update(
        user_id=user["id"],
        role=user["role"],
        full_name=user["full_name"],
    )

    return jsonify(
        user={
            "user_id": user["id"],
            "role": user["role"],
            "full_name": user["full_name"],
        }
    ), 200


@auth_bp.post("/logout")
def logout():
    session.clear()
    return jsonify(message="Logged out."), 200


@auth_bp.get("/me")
@login_required
def me():
    return jsonify(user=get_current_user()), 200