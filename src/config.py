import os

# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
INPUT_DIR = os.path.join(DATA_DIR, "input")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PREPROCESSED_DIR = os.path.join(OUTPUT_DIR, "preprocessed_pages")
JSON_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "json")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# Ensure dirs exist
for d in [OUTPUT_DIR, PREPROCESSED_DIR, JSON_OUTPUT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)
