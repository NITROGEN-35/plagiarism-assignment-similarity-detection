import argparse
import getpass
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask
from werkzeug.security import generate_password_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from app.config import Config
from app.db import transaction


EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def normalize_email(value):
    email = value.strip().lower()
    if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
        raise argparse.ArgumentTypeError("Enter a valid email address.")
    return email


def validate_name(value):
    name = value.strip()
    if not name or len(name) > 150:
        raise argparse.ArgumentTypeError(
            "Full name must be between 1 and 150 characters."
        )
    return name


def prompt_password():
    password = getpass.getpass("Instructor password (minimum 8 characters): ")
    confirmation = getpass.getpass("Confirm password: ")

    if password != confirmation:
        raise ValueError("Passwords do not match.")
    if len(password) < 8 or len(password) > 1024:
        raise ValueError("Password must be between 8 and 1024 characters.")

    return password


def main():
    parser = argparse.ArgumentParser(
        description="Create, update, and activate an instructor account."
    )
    parser.add_argument("--full-name", required=True, type=validate_name)
    parser.add_argument("--email", required=True, type=normalize_email)
    args = parser.parse_args()

    try:
        password = prompt_password()
    except ValueError as exc:
        parser.error(str(exc))

    password_hash = generate_password_hash(password)

    app = Flask(__name__)
    app.config.from_object(Config)

    with app.app_context():
        with transaction() as cursor:
            cursor.execute(
                "SELECT id FROM users WHERE email = %s",
                (args.email,),
            )
            existing_user = cursor.fetchone()

            if existing_user:
                cursor.execute(
                    """
                    UPDATE users
                    SET full_name = %s,
                        password_hash = %s,
                        role = 'instructor',
                        is_active = TRUE
                    WHERE id = %s
                    """,
                    (args.full_name, password_hash, existing_user["id"]),
                )
                user_id = existing_user["id"]
                action = "Updated and activated"
            else:
                cursor.execute(
                    """
                    INSERT INTO users (
                        full_name,
                        email,
                        password_hash,
                        role,
                        is_active
                    )
                    VALUES (%s, %s, %s, 'instructor', TRUE)
                    """,
                    (args.full_name, args.email, password_hash),
                )
                user_id = cursor.lastrowid
                action = "Created and activated"

    print(f"{action} instructor account (user_id={user_id}, email={args.email}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())