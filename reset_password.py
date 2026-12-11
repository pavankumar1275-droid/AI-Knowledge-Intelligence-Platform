from getpass import getpass
from backend.auth.database import SessionLocal
from backend.auth.models import User
from backend.auth.security import hash_password

db = SessionLocal()

try:
    email = input("Enter your registered email: ").strip().lower()

    user = db.query(User).filter(
        User.email == email
    ).first()

    if not user:
        print("Account not found.")
    else:
        new_password = getpass("Enter your new password: ")
        confirm_password = getpass("Confirm your new password: ")

        if len(new_password) < 8:
            print("Password must contain at least 8 characters.")
        elif new_password != confirm_password:
            print("Passwords do not match.")
        else:
            user.hashed_password = hash_password(new_password)
            db.commit()
            print("Password reset successful!")

finally:
    db.close()