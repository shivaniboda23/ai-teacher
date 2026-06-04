from database import *
import sqlite3

conn = sqlite3.connect("database/chat_history.db")

cursor = conn.cursor()

cursor.execute("DELETE FROM messages")
cursor.execute("DELETE FROM chat_sessions")

conn.commit()
conn.close()

print("Database Cleared")