import sqlite3
from config.settings import settings

def init_db():
    conn = sqlite3.connect(settings.SQLITE_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS failure_traces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_query TEXT,
            failed_query TEXT,
            error_type TEXT,
            context TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS successful_rewrites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_query TEXT UNIQUE,
            optimal_query TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_failure_trajectory(original_query: str, failed_query: str, error_type: str, context: str):
    conn = sqlite3.connect(settings.SQLITE_DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO failure_traces (original_query, failed_query, error_type, context) VALUES (?, ?, ?, ?)",
        (original_query, failed_query, error_type, context)
    )
    conn.commit()
    conn.close()

def check_learned_rewrite(query: str) -> str:
    conn = sqlite3.connect(settings.SQLITE_DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT optimal_query FROM successful_rewrites WHERE LOWER(TRIM(original_query)) = LOWER(TRIM(?))",
        (query,)
    )
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else query