import re

# ---------------------------
# Optional dependencies
# ---------------------------

# NLTK (tokenization / stopwords)
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
    _HAS_NLTK = True
except Exception:
    STOP_WORDS = set()
    _HAS_NLTK = False

# spaCy (lemmatization)
try:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
        _HAS_SPACY = True
    except Exception:
        nlp = None
        _HAS_SPACY = False
except Exception:
    nlp = None
    _HAS_SPACY = False

# TextBlob (sentiment)
try:
    from textblob import TextBlob
    _HAS_TEXTBLOB = True
except Exception:
    _HAS_TEXTBLOB = False


# ---------------------------
# Text cleaning
# ---------------------------

def clean_text(text: str) -> str:
    """
    Plain, consistent cleaning for matching and classification.
    Designed to be stable in hosted environments (Streamlit Cloud).
    """
    if text is None:
        return ""

    text = str(text).lower().strip()
    text = re.sub(r"http\S+", "", text)        # remove links
    text = re.sub(r"[^a-z\s]", " ", text)      # keep letters/spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenization + stopword removal (if NLTK available)
    if _HAS_NLTK:
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in STOP_WORDS]
    else:
        tokens = text.split()

    # Lemmatization (if spaCy available)
    if _HAS_SPACY and nlp is not None:
        doc = nlp(" ".join(tokens))
        tokens = [tok.lemma_ for tok in doc if tok.lemma_ != "-PRON-"]

    return " ".join(tokens).strip()


# ---------------------------
# Sentiment (tone only)
# ---------------------------

def sentiment_score(text: str) -> float:
    """
    Basic tone signal used only to soften responses.
    Falls back to neutral if TextBlob is unavailable.
    """
    if not text:
        return 0.0

    if _HAS_TEXTBLOB:
        try:
            return float(TextBlob(text).sentiment.polarity)
        except Exception:
            return 0.0

    # Simple fallback heuristic
    t = text.lower()
    negative_terms = [
        "angry", "mad", "upset", "frustrated", "annoyed",
        "terrible", "worst", "unacceptable", "hate"
    ]
    if any(w in t for w in negative_terms):
        return -0.3

    return 0.0
