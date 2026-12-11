import os
from pathlib import Path

from app import create_app


def load_env_file():
    """Read simple KEY=value lines from .env (e.g. IG_USERNAME=my_dummy_account)."""
    env_file = Path(__file__).resolve().parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


load_env_file()

if os.getenv("IG_USERNAME"):
    print(f"Instagram login session: @{os.getenv('IG_USERNAME')}")
else:
    print("No IG_USERNAME set: profiles are fetched without login (Instagram often blocks this).")

app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
