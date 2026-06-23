import sqlite3
from datetime import datetime
import pandas as pd
import config

# Database connection
conn = sqlite3.connect(config.DATABASE_PATH)
cursor = conn.cursor()

# Create attendance table
cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance(
id INTEGER PRIMARY KEY AUTOINCREMENT,
name TEXT,
date TEXT,
time TEXT
)
""")

conn.commit()


# Check if attendance already marked today
def is_already_marked(name):

    today = str(datetime.now().date())

    cursor.execute(
        "SELECT * FROM attendance WHERE name=? AND date=?",
        (name, today)
    )

    data = cursor.fetchone()

    if data is None:
        return False
    else:
        return True


# Mark attendance
def mark_attendance(name):

    if is_already_marked(name):
        return False

    current_date = str(datetime.now().date())
    current_time = str(datetime.now().time())

    cursor.execute(
        "INSERT INTO attendance(name,date,time) VALUES(?,?,?)",
        (name, current_date, current_time)
    )

    conn.commit()

    print(name, "attendance marked")

    return True


# Export database to CSV
def export_csv():

    df = pd.read_sql_query("SELECT * FROM attendance", conn)

    df.to_csv(config.EXPORT_PATH, index=False)

    print("Attendance exported to CSV")


# Close database
def close_database():

    conn.close()