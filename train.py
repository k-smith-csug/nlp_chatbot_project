import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

BANK_PATH = Path("data/processed/response_bank.csv")
MODELS_DIR = Path("models")


def train():
    if not BANK_PATH.exists():
        raise FileNotFoundError("Missing response_bank.csv. Run python -m src.build_expanded_response_bank")

    df = pd.read_csv(BANK_PATH).dropna(subset=["clean_input", "intent", "response_text"]).copy()

    # Critical: remove empty/whitespace clean_input rows
    df["clean_input"] = df["clean_input"].astype(str).str.strip()
    df = df[df["clean_input"].str.len() > 0].copy()

    if len(df) < 50:
        raise RuntimeError(
            f"response_bank.csv has too few usable rows after cleaning (rows={len(df)}). "
            "This usually means clean_text() is stripping everything. "
            "Open response_bank.csv and check if clean_input is mostly blank."
        )

    # -------------------------
    # 1) Intent model
    # -------------------------
    X = df["clean_input"].tolist()
    y = df["intent"].astype(str).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    intent_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("clf", LogisticRegression(max_iter=250, class_weight="balanced"))
    ])
    intent_pipe.fit(X_train, y_train)
    y_pred = intent_pipe.predict(X_test)

    print("\nIntent classifier report:\n")
    print(classification_report(y_test, y_pred))

    # -------------------------
    # 2) Retrieval bank
    # -------------------------
    # Use a slightly gentler vectorizer for small/cleaned vocab situations
    retrieval_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,              # <- important: avoids empty vocab if vocab is small
        token_pattern=r"(?u)\b\w+\b"  # keep single-letter tokens if your cleaner is aggressive
    )

    docs = df["clean_input"].tolist()
    tfidf_matrix = retrieval_vectorizer.fit_transform(docs)

    # If we still somehow got empty vocab, fail loudly with actionable info
    if len(retrieval_vectorizer.vocabulary_) == 0:
        raise RuntimeError(
            "Retrieval vectorizer vocabulary is empty even after filtering. "
            "This indicates clean_text() is producing blank strings for most inputs."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(intent_pipe, MODELS_DIR / "intent_model.joblib")
    joblib.dump(retrieval_vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(tfidf_matrix, MODELS_DIR / "response_index.joblib")
    joblib.dump(df[["input_text", "clean_input", "response_text", "intent"]], MODELS_DIR / "response_table.joblib")

    print("\nSaved models to:", MODELS_DIR.resolve())
    print("Retrieval rows (expanded bank):", len(df))
    print("Retrieval vocab size:", len(retrieval_vectorizer.vocabulary_))


if __name__ == "__main__":
    train()
