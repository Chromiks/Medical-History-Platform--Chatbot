import os
import sqlite3

DB_PATH = "../data/metadata/urls.db"

def init_db():
	os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
	conn = sqlite3.connect(DB_PATH)
	c = conn.cursor()
	c.execute("""
        CREATE TABLE IF NOT EXISTS url_map (
            filename TEXT PRIMARY KEY,
            url TEXT NOT NULL
        )
    """)
	conn.commit()
	conn.close()

def save_url(filename, url):
	conn = sqlite3.connect(DB_PATH)
	c = conn.cursor()
	c.execute("INSERT OR REPLACE INTO url_map (filename, url) VALUES (?, ?)", (filename, url))
	conn.commit()
	conn.close()

def get_url(filename):
	conn = sqlite3.connect(DB_PATH)
	c = conn.cursor()
	c.execute("SELECT url FROM url_map WHERE filename = ?", (filename,))
	result = c.fetchone()
	conn.close()
	return result[0] if result else None