from __future__ import annotations

import importlib.util
import sqlite3
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from flask import Flask, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model .py"
MODEL_PKL = BASE_DIR / "model .pkl"
DB_PATH = BASE_DIR / "student_predictions.db"


def load_model_module():
    spec = importlib.util.spec_from_file_location("student_performance_model", MODEL_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load model module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model_module = load_model_module()
model_module.load_model(MODEL_PKL)


def get_db_connection() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with get_db_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                student_name TEXT NOT NULL,
                branch_name TEXT NOT NULL,
                gender TEXT NOT NULL,
                study_hours REAL NOT NULL,
                attendance REAL NOT NULL,
                assignment_score REAL NOT NULL,
                sleep_hours REAL NOT NULL,
                tutoring_hours REAL NOT NULL,
                parental_support REAL NOT NULL,
                stress_level REAL NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.commit()

        columns = [row[1] for row in connection.execute("PRAGMA table_info(prediction_records)").fetchall()]
        if "user_id" not in columns:
            connection.execute("ALTER TABLE prediction_records ADD COLUMN user_id INTEGER")
            connection.commit()


def require_login(view: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def save_prediction(
    profile: dict[str, str],
    payload: dict[str, float],
    result: dict[str, Any],
    user_id: int,
) -> None:
    with get_db_connection() as connection:
        connection.execute(
            """
            INSERT INTO prediction_records (
                user_id, student_name, branch_name, gender,
                study_hours, attendance, assignment_score,
                sleep_hours, tutoring_hours, parental_support, stress_level,
                prediction, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                profile.get("StudentName", ""),
                profile.get("BranchName", ""),
                profile.get("Gender", ""),
                payload.get("StudyHours", 0.0),
                payload.get("Attendance", 0.0),
                payload.get("AssignmentScore", 0.0),
                payload.get("SleepHours", 0.0),
                payload.get("TutoringHours", 0.0),
                payload.get("ParentalSupport", 0.0),
                payload.get("StressLevel", 0.0),
                result.get("label", ""),
                result.get("confidence", 0.0),
            ),
        )
        connection.commit()


init_db()
app = Flask(__name__)
app.secret_key = "student-performance-project-secret-key"


@app.route("/", methods=["GET"])
@require_login
def index():
    return render_template("index.html", username=session.get("username"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("index"))

    if request.method == "POST":
        login_identifier = request.form.get(
            "login", request.form.get("username", "")
        ).strip()
        password = request.form.get("password", "")

        if not login_identifier or not password:
            return render_template(
                "login.html",
                error="Please enter your username or email and password.",
                login=login_identifier,
            )

        with get_db_connection() as connection:
            user = connection.execute(
                """
                SELECT * FROM users
                WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE
                """,
                (login_identifier, login_identifier),
            ).fetchone()

        if user is not None and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("index"))

        return render_template(
            "login.html",
            error="Invalid username/email or password. Check your details or create an account.",
            login=login_identifier,
        )

    return render_template("login.html")


@app.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id"):
        return redirect(url_for("index"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not all([full_name, username, email, password, confirm_password]):
            return render_template(
                "register.html",
                error="Please fill in all fields.",
                full_name=full_name,
                username=username,
                email=email,
            )

        if password != confirm_password:
            return render_template(
                "register.html",
                error="Passwords do not match.",
                full_name=full_name,
                username=username,
                email=email,
            )

        if len(password) < 6:
            return render_template(
                "register.html",
                error="Password must be at least 6 characters long.",
                full_name=full_name,
                username=username,
                email=email,
            )

        with get_db_connection() as connection:
            existing_user = connection.execute(
                """
                SELECT id FROM users
                WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE
                """,
                (username, email),
            ).fetchone()

            if existing_user is not None:
                return render_template(
                    "register.html",
                    error="Username or email already exists. Please log in or choose another.",
                    full_name=full_name,
                    username=username,
                    email=email,
                )

            connection.execute(
                """
                INSERT INTO users (full_name, username, email, password_hash)
                VALUES (?, ?, ?, ?)
                """,
                (full_name, username, email, generate_password_hash(password)),
            )
            connection.commit()

        return redirect(url_for("login", registered=1))

    return render_template("register.html")


@app.route("/dashboard")
@require_login
def dashboard():
    with get_db_connection() as connection:
        total_predictions = connection.execute(
            "SELECT COUNT(*) FROM prediction_records WHERE user_id = ?",
            (session["user_id"],),
        ).fetchone()[0]
        branch_counts = connection.execute(
            """
            SELECT branch_name, COUNT(*) AS prediction_count
            FROM prediction_records
            WHERE user_id = ?
            GROUP BY branch_name
            ORDER BY prediction_count DESC, branch_name
            """,
            (session["user_id"],),
        ).fetchall()
    return render_template(
        "dashboard.html",
        total_predictions=total_predictions,
        branch_counts=branch_counts,
    )


@app.route("/records")
@require_login
def records():
    search = request.args.get("search", "").strip()
    escaped_search = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    with get_db_connection() as connection:
        if search:
            rows = connection.execute(
                """
                SELECT id, student_name, branch_name, gender, study_hours, attendance,
                       assignment_score, sleep_hours, tutoring_hours, parental_support,
                       stress_level, prediction, confidence, created_at
                FROM prediction_records
                WHERE user_id = ? AND student_name LIKE ? ESCAPE '\\'
                ORDER BY id DESC
                """,
                (session["user_id"], f"%{escaped_search}%"),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT id, student_name, branch_name, gender, study_hours, attendance,
                       assignment_score, sleep_hours, tutoring_hours, parental_support,
                       stress_level, prediction, confidence, created_at
                FROM prediction_records
                WHERE user_id = ?
                ORDER BY id DESC
                """,
                (session["user_id"],),
            ).fetchall()
    return render_template("records.html", records=rows, search=search)


@app.route("/records/<int:record_id>/delete", methods=["POST"])
@require_login
def delete_record(record_id: int):
    with get_db_connection() as connection:
        connection.execute(
            "DELETE FROM prediction_records WHERE id = ? AND user_id = ?",
            (record_id, session["user_id"]),
        )
        connection.commit()
    return redirect(url_for("records", search=request.form.get("search", "")))


@app.route("/predict", methods=["POST"])
@require_login
def predict():
    try:
        payload = {}
        profile = {}

        profile_fields = {
            "StudentName": "Student Name",
            "BranchName": "Branch Name",
            "Gender": "Gender",
        }
        for key, label in profile_fields.items():
            value = request.form.get(key)
            if value is None or value.strip() == "":
                raise ValueError(f"Missing required value: {label}")
            profile[key] = value.strip()

        required_fields = {
            "StudyHours": (1.0, 12.0),
            "Attendance": (0.0, 100.0),
            "AssignmentScore": (0.0, 100.0),
            "SleepHours": (4.0, 12.0),
            "TutoringHours": (0.0, 10.0),
            "ParentalSupport": (1.0, 3.0),
            "StressLevel": (1.0, 10.0),
        }

        for key, (minimum, maximum) in required_fields.items():
            raw_value = request.form.get(key)
            if raw_value is None or raw_value == "":
                raise ValueError(f"Missing required value: {key}")

            value = float(raw_value)
            if value < minimum or value > maximum:
                raise ValueError(f"{key} must be between {minimum} and {maximum}.")
            payload[key] = value

        result = model_module.predict_performance(payload)
        save_prediction(profile, payload, result, session["user_id"])
        return render_template(
            "result.html",
            label=result["label"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            payload=payload,
            profile=profile,
        )
    except ValueError as exc:
        return render_template("index.html", error=str(exc), username=session.get("username"))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
