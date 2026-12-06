from contextlib import contextmanager

import mysql.connector
from flask import current_app


def get_db_connection():
    """
    Create a new MySQL connection.

    The caller is responsible for closing the connection.
    """
    return mysql.connector.connect(
        **current_app.config["MYSQL_CONFIG"]
    )


@contextmanager
def transaction(*, dictionary=True):
    """
    Execute database operations inside one transaction.

    Successful execution:
        COMMIT

    Any exception:
        ROLLBACK and re-raise the original exception.

    The cursor and connection are always closed.
    """

    connection = get_db_connection()
    cursor = None

    try:
        cursor = connection.cursor(dictionary=dictionary)

        yield cursor

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        if cursor is not None:
            cursor.close()

        connection.close()