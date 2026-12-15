"""Launch the classroom app without putting secrets in code or command history."""
from getpass import getpass
import os

import uvicorn

if __name__ == "__main__":
    for key, label in [
        ("OPENAI_API_KEY", "OpenAI API key"),
        ("ADMIN_GARDEN_PASSWORD", "Choose a password for admin-garden"),
    ]:
        if not os.getenv(key):
            value = getpass(label + ": ")
            if not value.strip() or len(value) > 128 and key != "OPENAI_API_KEY":
                raise SystemExit("Please enter a valid value.")
            os.environ[key] = value
    print("Open http://127.0.0.1:8000 and sign in as admin-garden.")
    uvicorn.run("main:app", host="127.0.0.1", port=8000)
