from database import *

init_db()

chat_id = create_chat("Test Chat")

print("Created:", chat_id)

print(get_chats())
