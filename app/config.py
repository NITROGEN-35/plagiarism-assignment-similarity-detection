import os


class Config:

    # Flask configuration
    SECRET_KEY = os.environ.get("SECRET_KEY")

    # Session cookie security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = (
        os.environ.get("SESSION_COOKIE_SECURE", "False").lower()
        == "true"
    )

    # Database configuration
    MYSQL_CONFIG = {
        "host": os.environ.get("MYSQL_HOST", "127.0.0.1"),
        "port": int(os.environ.get("MYSQL_PORT", "3306")),
        "user": os.environ.get("MYSQL_USER", "root"),
        "password": os.environ.get("MYSQL_PASSWORD", ""),
        "database": os.environ.get(
            "MYSQL_DATABASE",
            "plagiarism_detector"
        ),
        "charset": "utf8mb4",
        "use_unicode": True,
        "autocommit": False,
        "connection_timeout": 10,
    }

    # Upload limits (bytes)
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024

    # Extracted text limit
    MAX_EXTRACTED_CHARS = 200_000

    @classmethod
    def validate(cls):
        if not cls.SECRET_KEY:
            raise RuntimeError(
                "SECRET_KEY environment variable is required."
            )

        if not cls.MYSQL_CONFIG["password"]:
            raise RuntimeError(
                "MYSQL_PASSWORD environment variable is required."
            )