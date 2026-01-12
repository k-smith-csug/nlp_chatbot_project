import re
import nltk
import spacy
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# One-time downloads (safe if already present)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

nlp = spacy.load("en_core_web_sm")
STOP_WORDS = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    """Plain, consistent cleaning for matching and classification."""
    if text is None:
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"http\S+", "", text)        # remove links
    text = re.sub(r"[^a-z\s]", " ", text)      # keep letters/spaces
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]

    doc = nlp(" ".join(tokens))
    lemmas = [tok.lemma_ for tok in doc if tok.lemma_ != "-PRON-"]

    return " ".join(lemmas).strip()

def sentiment_score(text: str) -> float:
    """Basic tone signal; used for 'calm + helpful' wording choices."""
    if not text:
        return 0.0
    return float(TextBlob(text).sentiment.polarity)
