
from pathlib import Path

STOPWORDS_PATH = Path(__file__).parent / "arabic_stop_words.txt"


def load_arabic_stopwords():
    with open(STOPWORDS_PATH, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def preprocess_text(text: str):
    stopwords = load_arabic_stopwords()
    tokens = text.split()
    tokens = [t for t in tokens if t not in stopwords]
    return " ".join(tokens)
