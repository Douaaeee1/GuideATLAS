import csv
from pathlib import Path
from datetime import datetime

LOG_FILE = Path(__file__).parent.parent / "data" / "questions_log.csv"


def log_interaction(question: str, chunks_used: int = 0):
    """
    Enregistre chaque question utilisateur dans un fichier CSV.
    Colonnes :
    - date
    - time
    - question
    - chunks_used
    """
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    file_exists = LOG_FILE.exists()

    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")

        if not file_exists:
            writer.writerow(["date", "time", "question", "chunks_used"])

        writer.writerow([
            date_str,
            time_str,
            question,
            chunks_used,
        ])