import os
import re
import sqlite3

from pathlib import Path
from contextlib import closing

from flask import (
    Blueprint,
    request,
    jsonify,
    session,
    current_app
)

from flask_wtf.csrf import (
    generate_csrf,
    validate_csrf
)

from wtforms.validators import ValidationError

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "users.db"

auth = Blueprint("auth", __name__)


# ==========================================
# DATABASE CONNECTION
# ==========================================



def get_db():

    connection = sqlite3.connect(
        DB_PATH,
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    return connection


# ==========================================
# CREATE USERS TABLE
# ==========================================



def init_auth_db():

    with closing(get_db()) as connection:

        # Registered users

        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (

                id INTEGER PRIMARY KEY
                    AUTOINCREMENT,

                full_name TEXT NOT NULL,

                email TEXT NOT NULL
                    COLLATE NOCASE UNIQUE,

                password_hash TEXT NOT NULL,

                created_at DATETIME
                    DEFAULT CURRENT_TIMESTAMP

            )
        """)

        # User-specific prediction history

        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (

                id INTEGER PRIMARY KEY
                    AUTOINCREMENT,

                user_id INTEGER NOT NULL,

                record_index INTEGER NOT NULL,

                prediction TEXT NOT NULL,

                attack_category TEXT,

                confidence REAL,

                severity TEXT,

                actual_label TEXT,

                actual_category TEXT,

                recommendation TEXT,

                created_at DATETIME NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE

            )
        """)

        # Improve account-specific history queries

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
                idx_prediction_history_user

            ON prediction_history (
                user_id,
                id DESC
            )
        """)
        # Add dataset identification to existing history

        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(prediction_history)"
            ).fetchall()
        }

        if "dataset_id" not in columns:

            connection.execute("""
                ALTER TABLE prediction_history
                ADD COLUMN dataset_id TEXT NOT NULL
                DEFAULT 'unsw'
            """)
        connection.commit()

    print("Authentication database initialized.")

    print("Prediction history database initialized.")

# ==========================================
# USER REGISTRATION
# ==========================================

@auth.route("/api/auth/signup", methods=["POST"])
def signup():

    if not csrf_is_valid():

        return jsonify({
            "status": "error",
            "message": "Invalid security token."
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "status": "error",
            "message": "Invalid request."
        }), 400

    full_name = data.get("full_name", "")
    email = data.get("email", "")
    password = data.get("password", "")
    confirm_password = data.get(
        "confirm_password",
        ""
    )

    if not all(
        isinstance(value, str)
        for value in (
            full_name,
            email,
            password,
            confirm_password
        )
    ):

        return jsonify({
            "status": "error",
            "message": "Invalid input."
        }), 400

    full_name = full_name.strip()
    email = email.strip().lower()

    # Validate full name

    if not 2 <= len(full_name) <= 100:

        return jsonify({
            "status": "error",
            "message": "Enter a valid full name."
        }), 400

    # Validate email

    email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

    if (
        len(email) > 254
        or not re.fullmatch(email_pattern, email)
    ):

        return jsonify({
            "status": "error",
            "message": "Enter a valid email address."
        }), 400

    # Validate password

    if not 12 <= len(password) <= 128:

        return jsonify({
            "status": "error",
            "message": (
                "Password must contain "
                "12 to 128 characters."
            )
        }), 400

    # Confirm password

    if password != confirm_password:

        return jsonify({
            "status": "error",
            "message": "Passwords do not match."
        }), 400

    # Hash password securely

    password_hash = generate_password_hash(
        password
    )

    try:

        with closing(get_db()) as connection:

            connection.execute("""
                INSERT INTO users (
                    full_name,
                    email,
                    password_hash
                )
                VALUES (?, ?, ?)
            """, (
                full_name,
                email,
                password_hash
            ))

            connection.commit()

        return jsonify({
            "status": "success",
            "message": (
                "Account created successfully. "
                "Please sign in."
            )
        }), 201

    except sqlite3.IntegrityError:

        return jsonify({
            "status": "error",
            "message": (
                "An account with this email "
                "already exists."
            )
        }), 409

    except sqlite3.Error:

        current_app.logger.exception(
            "Registration database error"
        )

        return jsonify({
            "status": "error",
            "message": "Unable to create account."
        }), 500


# ==========================================
# USER LOGIN
# ==========================================

@auth.route("/api/auth/login", methods=["POST"])
def login():

    if not csrf_is_valid():

        return jsonify({
            "status": "error",
            "message": "Invalid security token."
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "status": "error",
            "message": "Invalid request."
        }), 400

    email = data.get("email", "")
    password = data.get("password", "")

    if (
        not isinstance(email, str)
        or not isinstance(password, str)
    ):

        return jsonify({
            "status": "error",
            "message": "Invalid input."
        }), 400

    email = email.strip().lower()

    if (
        not email
        or not password
        or len(email) > 254
        or len(password) > 128
    ):

        return jsonify({
            "status": "error",
            "message": "Invalid email or password."
        }), 401

    with closing(get_db()) as connection:

        user = connection.execute("""
            SELECT *
            FROM users
            WHERE email = ?
        """, (email,)).fetchone()

    if user is None or not check_password_hash(
        user["password_hash"],
        password
    ):

        return jsonify({
            "status": "error",
            "message": "Invalid email or password."
        }), 401

    # Create authenticated session

    session.clear()

    session["user_id"] = user["id"]

    session.permanent = True

    return jsonify({
        "status": "success",
        "message": "Login successful.",
        "user": {
            "id": user["id"],
            "full_name": user["full_name"],
            "email": user["email"]
        }
    })


# ==========================================
# CURRENT USER PROFILE
# ==========================================

@auth.route("/api/auth/me", methods=["GET"])
def current_user_profile():

    user_id = session.get("user_id")

    if not user_id:

        return jsonify({
            "status": "error",
            "message": "Authentication required."
        }), 401

    with closing(get_db()) as connection:

        user = connection.execute("""
            SELECT id, full_name, email, created_at
            FROM users
            WHERE id = ?
        """, (user_id,)).fetchone()

    if user is None:

        session.clear()

        return jsonify({
            "status": "error",
            "message": "User not found."
        }), 401

    response = jsonify({
        "status": "success",
        "user": dict(user)
    })

    response.headers["Cache-Control"] = "no-store"

    return response


# ==========================================
# USER LOGOUT
# ==========================================

@auth.route("/api/auth/logout", methods=["POST"])
def logout():

    if not csrf_is_valid():

        return jsonify({
            "status": "error",
            "message": "Invalid security token."
        }), 400

    session.clear()

    return jsonify({
        "status": "success",
        "message": "Logged out successfully."
    })


# ==========================================
# INITIALIZE AUTHENTICATION
# ==========================================

def init_auth(app):

    from datetime import timedelta

    secret_key = os.environ.get(
        "NIDS_SECRET_KEY"
    )

    if not secret_key or len(secret_key) < 32:

        raise RuntimeError(
            "Configure NIDS_SECRET_KEY before "
            "starting the application."
        )

    app.config.update(

        SECRET_KEY=secret_key,

        SESSION_COOKIE_NAME="nids_session",

        SESSION_COOKIE_HTTPONLY=True,

        SESSION_COOKIE_SAMESITE="Lax",

        SESSION_COOKIE_SECURE=(
            os.environ.get("NIDS_HTTPS") == "1"
        ),

        PERMANENT_SESSION_LIFETIME=timedelta(
            hours=8
        )

    )

    init_auth_db()

    app.register_blueprint(auth)

    # ==========================================
# SAVE USER PREDICTION HISTORY
# ==========================================



def save_user_prediction(user_id, result):

    dataset_id = result.get("dataset_id", "unsw")

    if dataset_id not in ("unsw", "bot_iot"):
        raise ValueError("Invalid prediction dataset.")

    with closing(get_db()) as connection:

        cursor = connection.execute("""
            INSERT INTO prediction_history (

                user_id,
                record_index,
                prediction,
                attack_category,
                confidence,
                severity,
                actual_label,
                actual_category,
                recommendation,
                dataset_id

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

        """, (

            user_id,

            int(result["index"]),

            result["prediction"],

            result.get("attack_category"),

            result.get("confidence_percentage"),

            result.get("severity"),

            result.get("actual_label"),

            result.get("actual_category"),

            result.get("recommendation"),

            dataset_id

        ))

        connection.commit()

        return cursor.lastrowid

# ==========================================
# GET CURRENT USER'S PREDICTION HISTORY
# ==========================================

@auth.route("/api/history", methods=["GET"])
def get_user_history():

    user_id = session.get("user_id")

    if not user_id:

        return jsonify({

            "status": "error",

            "message": "Authentication required."

        }), 401

    try:

        with closing(get_db()) as connection:

            rows = connection.execute("""

                SELECT

                    id,
                    dataset_id,

                    record_index AS "index",

                    prediction,

                    attack_category AS category,

                    confidence,

                    severity,

                    actual_label,

                    actual_category,

                    recommendation,

                    created_at AS time

                FROM prediction_history

                WHERE user_id = ?

                ORDER BY id DESC

                LIMIT 1000

            """, (user_id,)).fetchall()

        records = [
            dict(row)
            for row in rows
        ]

        return jsonify({

            "status": "success",

            "records": records,

            "total_records": len(records)

        })

    except Exception:

        current_app.logger.exception(
            "Prediction history loading failed."
        )

        return jsonify({

            "status": "error",

            "message": "Unable to load prediction history."

        }), 500


# ==========================================
# CLEAR CURRENT USER'S HISTORY
# ==========================================

@auth.route("/api/history/clear", methods=["POST"])
def clear_user_history():

    user_id = session.get("user_id")

    if not user_id:

        return jsonify({

            "status": "error",

            "message": "Authentication required."

        }), 401

    if not csrf_is_valid():

        return jsonify({

            "status": "error",

            "message": "Invalid security token."

        }), 400

    try:

        with closing(get_db()) as connection:

            cursor = connection.execute("""

                DELETE FROM prediction_history

                WHERE user_id = ?

            """, (user_id,))

            deleted_records = cursor.rowcount

            connection.commit()

        return jsonify({

            "status": "success",

            "message": "Prediction history cleared.",

            "deleted_records": deleted_records

        })

    except Exception:

        current_app.logger.exception(
            "Prediction history deletion failed."
        )

        return jsonify({

            "status": "error",

            "message": "Unable to clear prediction history."

        }), 500


# ==========================================
# END OF USER PREDICTION HISTORY API
# ==========================================


def csrf_is_valid():

    try:

        validate_csrf(
            request.headers.get("X-CSRF-Token")
        )

        return True

    except ValidationError:

        return False


@auth.route("/api/auth/csrf", methods=["GET"])
def get_csrf_token():

    response = jsonify({
        "status": "success",
        "csrf_token": generate_csrf()
    })

    response.headers["Cache-Control"] = "no-store"

    return response

import csv
import io

from flask import send_file
from datetime import datetime


def safe_csv_value(value):

    if value is None:
        return ""

    if isinstance(value, (int, float)):
        return value

    value = str(value)

    if value.lstrip().startswith(
        ("=", "+", "-", "@")
    ) or value.startswith(("\t", "\r", "\n")):

        return "'" + value

    return value



@auth.route("/api/history/download", methods=["GET"])
def download_user_history():

    user_id = session.get("user_id")

    if not user_id:
        return jsonify({
            "status": "error",
            "message": "Authentication required."
        }), 401

    try:

        with closing(get_db()) as connection:

            rows = connection.execute("""
                SELECT
                    created_at,
                    CASE dataset_id
                        WHEN 'unsw' THEN 'UNSW-NB15'
                        WHEN 'bot_iot' THEN 'BoT-IoT'
                        ELSE dataset_id
                    END AS dataset,
                    record_index,
                    prediction,
                    attack_category,
                    confidence,
                    severity,
                    actual_label,
                    actual_category,
                    recommendation
                FROM prediction_history
                WHERE user_id = ?
                ORDER BY id DESC
            """, (user_id,)).fetchall()

        output = io.StringIO()

        writer = csv.writer(output)

        writer.writerow([
            "Time (UTC)",
            "Dataset",
            "Record Index",
            "Prediction",
            "Attack Category",
            "Confidence (%)",
            "Severity",
            "Actual Label",
            "Actual Category",
            "Recommendation"
        ])

        for row in rows:

            writer.writerow([
                safe_csv_value(value)
                for value in row
            ])

        csv_file = io.BytesIO(
            output.getvalue().encode("utf-8-sig")
        )

        filename = (
            "NIDS_Prediction_History_"
            + datetime.now().strftime("%Y-%m-%d")
            + ".csv"
        )

        response = send_file(
            csv_file,
            mimetype="text/csv",
            as_attachment=True,
            download_name=filename
        )

        response.headers["Cache-Control"] = "no-store"

        return response

    except Exception:

        current_app.logger.exception(
            "CSV export failed."
        )

        return jsonify({
            "status": "error",
            "message": "Unable to export prediction history."
        }), 500



    try:

        with closing(get_db()) as connection:

            rows = connection.execute(
                """"
                SELECT
                    created_at,
                    CASE dataset_id
                        WHEN 'unsw' THEN 'UNSW-NB15'
                        WHEN 'bot_iot' THEN 'BoT-IoT'
                        ELSE dataset_id
                    END AS dataset,
                    record_index,
                    prediction,
                    attack_category,
                    confidence,
                    severity,
                    actual_label,
                    actual_category,
                    recommendation
                FROM prediction_history
                WHERE user_id = ?
                ORDER BY id DESC
                """,
                (user_id,)
            ).fetchall()

        output = io.StringIO()

        writer = csv.writer(output)

        writer.writerow([
            "Time (UTC)",
            "Dataset",
            "Record Index",
            "Prediction",
            "Attack Category",
            "Confidence (%)",
            "Severity",
            "Actual Label",
            "Actual Category",
            "Recommendation"
        ])

        for row in rows:

            writer.writerow([
                safe_csv_value(value)
                for value in row
            ])

        csv_file = io.BytesIO(
            output.getvalue().encode("utf-8-sig")
        )

        filename = (
            "NIDS_Prediction_History_"
            + datetime.now().strftime("%Y-%m-%d")
            + ".csv"
        )

        response = send_file(
            csv_file,
            mimetype="text/csv",
            as_attachment=True,
            download_name=filename
        )

        response.headers["Cache-Control"] = "no-store"

        return response

    except Exception:

        current_app.logger.exception(
            "CSV export failed."
        )

        return jsonify({
            "status": "error",
            "message": "Unable to export prediction history."
        }), 500