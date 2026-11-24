"""Check that pip freeze in the running ui container gives exactly the pins in requirements-ui.txt.

Start the containers first (docker compose up -d --build), then run from the repo root
(docker compose needs docker-compose.yml in the working folder):
    .venv/bin/python scripts/checks/check_ui_pins.py
"""
import subprocess

freeze = subprocess.run(["docker", "compose", "exec", "ui", "pip", "freeze"],
                        capture_output=True, text=True, check=True).stdout.split()
with open("requirements-ui.txt") as f:
    pins = [line.strip() for line in f if line.strip() and not line.startswith("#")]

assert len(pins) == len(set(pins)), "a package is listed twice"
only_freeze = sorted(set(freeze) - set(pins))
only_file = sorted(set(pins) - set(freeze))
assert not only_freeze and not only_file, (only_freeze, only_file)
print(f"pip freeze in the ui container = requirements-ui.txt ({len(pins)} packages)")
