# =========================================================
# DATABASE.PY
# ChatGPT Style Chat History Storage
# =========================================================

import sqlite3
import os


# =========================================================
# DATABASE LOCATION
# =========================================================

DB_FOLDER = "database"
DB_PATH = os.path.join(DB_FOLDER, "chat_history.db")

os.makedirs(DB_FOLDER, exist_ok=True)

# =========================================================
# INITIALIZE DATABASE
# =========================================================

def init_db():

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    # Chat Sessions

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_sessions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # Messages

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS messages(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chat_id INTEGER,
        role TEXT,
        content TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY(chat_id)
        REFERENCES chat_sessions(id)
    )
    """)

    conn.commit()
    conn.close()

# =========================================================
# CREATE NEW CHAT
# =========================================================

def create_chat(title):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO chat_sessions(title)
        VALUES(?)
        """,
        (title,)
    )

    chat_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return chat_id

# =========================================================
# SAVE MESSAGE
# =========================================================

def save_message(chat_id, role, content):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO messages
        (
            chat_id,
            role,
            content
        )
        VALUES
        (
            ?,
            ?,
            ?
        )
        """,
        (
            chat_id,
            role,
            content
        )
    )

    conn.commit()
    conn.close()

# =========================================================
# GET ALL CHATS
# =========================================================

def get_chats():

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
    SELECT
        id,
        title,
        created_at
    FROM chat_sessions
    ORDER BY id DESC
    """)

    chats = cursor.fetchall()

    conn.close()

    return chats

# =========================================================
# GET CHAT MESSAGES
# =========================================================

def get_messages(chat_id):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            role,
            content
        FROM messages
        WHERE chat_id = ?
        ORDER BY id ASC
        """,
        (chat_id,)
    )

    messages = cursor.fetchall()

    conn.close()

    return messages

# =========================================================
# DELETE CHAT
# =========================================================

def delete_chat(chat_id):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM messages
        WHERE chat_id = ?
        """,
        (chat_id,)
    )

    cursor.execute(
        """
        DELETE FROM chat_sessions
        WHERE id = ?
        """,
        (chat_id,)
    )

    conn.commit()
    conn.close()

# =========================================================
# RENAME CHAT
# =========================================================

def rename_chat(chat_id, new_title):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE chat_sessions
        SET title = ?
        WHERE id = ?
        """,
        (
            new_title,
            chat_id
        )
    )

    conn.commit()
    conn.close()

# =========================================================
# SEARCH CHATS
# =========================================================

def search_chats(keyword):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            id,
            title,
            created_at
        FROM chat_sessions
        WHERE title LIKE ?
        ORDER BY id DESC
        """,
        (f"%{keyword}%",)
    )

    results = cursor.fetchall()

    conn.close()

    return results

# =========================================================
# CHAT COUNT
# =========================================================

def get_chat_count():

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
    SELECT COUNT(*)
    FROM chat_sessions
    """)

    count = cursor.fetchone()[0]

    conn.close()

    return count

# =========================================================
# MESSAGE COUNT
# =========================================================

def get_message_count():

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
    SELECT COUNT(*)
    FROM messages
    """)

    count = cursor.fetchone()[0]

    conn.close()

    return count

def update_chat_title(chat_id, title):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE chat_sessions
        SET title = ?
        WHERE id = ?
        """,
        (title, chat_id)
    )

    conn.commit()
    conn.close()
# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    init_db()

    print("✅ Database Ready")