"""Phase 3: student registration menu.   Run:  python register.py"""
import sys

import config
from database.database import Database, DatabaseError
from registration.student_registration import delete_student, list_students, register_student


def main():
    try:
        db = Database(config.DB_PATH)
    except DatabaseError as err:
        print(f"[ERROR] {err}")
        sys.exit(1)

    while True:
        print("\n==== Smart Attendance - Student Registration ====")
        print("1. Register a new student")
        print("2. List registered students")
        print("3. Delete a student")
        print("4. Exit")
        choice = input("Choose 1-4: ").strip()
        try:
            if choice == "1":
                register_student(db)
            elif choice == "2":
                list_students(db)
            elif choice == "3":
                delete_student(db)
            elif choice == "4":
                print("Bye!")
                break
            else:
                print("Please type 1, 2, 3 or 4.")
        except DatabaseError as err:
            print(f"[ERROR] {err}")
        except KeyboardInterrupt:
            print("\nCancelled.")


if __name__ == "__main__":
    main()
