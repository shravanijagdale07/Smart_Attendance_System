"""Table definitions. Phase 3 only needs the students table; later phases add more."""

STUDENTS_TABLE = """
CREATE TABLE IF NOT EXISTS students (
    student_id      TEXT PRIMARY KEY,                 -- e.g. ST001
    name            TEXT NOT NULL,
    roll_number     TEXT NOT NULL,
    class_name      TEXT NOT NULL,
    department      TEXT NOT NULL,
    face_embedding  BLOB,                             -- filled in Phase 4
    image_count     INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (roll_number, class_name, department)      -- same roll number cannot be registered twice
);
"""

ALL_TABLES = [STUDENTS_TABLE]
