import sqlite3

# Database name: footballgame.db
DB_NAME = 'footballgame.db'

conn = sqlite3.connect(DB_NAME)
cursor = conn.cursor()

cursor.execute("SELECT MIN(MatchID), MAX(MatchID), COUNT(*) FROM MatchTable")
print("MatchID range and total count:", cursor.fetchone())

# List all tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cursor.fetchall()
print("Tables in the database:")
for t in tables:
    print(" -", t[0])

# List column names for each table
print("\nColumns of each table:")
for t in tables:
    table_name = t[0]
    cursor.execute(f"PRAGMA table_info({table_name})")
    columns = cursor.fetchall()
    print(f"\n[{table_name}]")
    for col in columns:
        print(f"  {col[1]} ({col[2]})")

conn.close()