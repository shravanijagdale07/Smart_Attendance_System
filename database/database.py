"""SQLite access layer. All SQL lives here so the rest of the project never writes SQL."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np

from database.schema import ALL_TABLES


class DatabaseError(Exception):
    """Any database problem (file locked, disk full, corrupt file, ...)."""


class DuplicateStudentError(DatabaseError):
    """The student (same roll number, class and department) is already registered."""


class Database:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatabaseError(f"Cannot create database folder: {exc}") from exc
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn:
                conn.rollback()
            raise DatabaseError(f"Database error: {exc}") from exc
        except Exception:
            if conn:
                conn.rollback()
            raise
        finally:
            if conn:
                conn.close()

    def _init_schema(self):
        with self._connect() as conn:
            for statement in ALL_TABLES:
                conn.execute(statement)

    # ----- students -------------------------------------------------------
    def next_student_id(self) -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(CAST(SUBSTR(student_id, 3) AS INTEGER)) AS m FROM students"
            ).fetchone()
        return f"ST{(row['m'] or 0) + 1:03d}"

    def roll_exists(self, roll_number: str, class_name: str, department: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM students WHERE roll_number=? AND class_name=? AND department=?",
                (roll_number, class_name, department),
            ).fetchone()
        return row is not None

    def add_student(self, student_id: str, name: str, roll_number: str,
                    class_name: str, department: str, image_count: int) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    "INSERT INTO students (student_id, name, roll_number, class_name, "
                    "department, image_count) VALUES (?, ?, ?, ?, ?, ?)",
                    (student_id, name, roll_number, class_name, department, image_count),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateStudentError(
                    f"A student with roll number {roll_number} ({class_name}, {department}) "
                    f"or ID {student_id} already exists."
                ) from exc

    def list_students(self) -> List[sqlite3.Row]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT student_id, name, roll_number, class_name, department, image_count "
                "FROM students ORDER BY student_id"
            ).fetchall()

    def get_student(self, student_id: str) -> Optional[sqlite3.Row]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM students WHERE student_id=?", (student_id,)
            ).fetchone()

    def delete_student(self, student_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM students WHERE student_id=?", (student_id,))
            return cur.rowcount > 0

    # ----- face embeddings (Phase 4) ----------------------------------------
    def save_embeddings(self, student_id: str, embeddings: np.ndarray) -> None:
        """Store all face embeddings of one student (shape n x 128) in the students table."""
        blob = np.ascontiguousarray(embeddings, dtype=np.float32).tobytes()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE students SET face_embedding=? WHERE student_id=?", (blob, student_id)
            )
            if cur.rowcount == 0:
                raise DatabaseError(f"No student with ID {student_id}.")

    def load_gallery(self, dim: int = 128) -> list:
        """Return [{student_id, name, embeddings (n x dim)}] for every student with saved embeddings."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT student_id, name, face_embedding FROM students "
                "WHERE face_embedding IS NOT NULL ORDER BY student_id"
            ).fetchall()
        gallery = []
        for r in rows:
            try:
                arr = np.frombuffer(r["face_embedding"], dtype=np.float32).reshape(-1, dim).copy()
            except ValueError:
                continue                                   # damaged data: skip this student
            if len(arr):
                gallery.append({"student_id": r["student_id"], "name": r["name"], "embeddings": arr})
        return gallery
