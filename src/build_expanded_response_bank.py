import pandas as pd
from pathlib import Path
import random

from src.preprocess import clean_text

RSICS_MSGS = Path("data/processed/rsics_user_messages.csv")
INTENT_ANSWERS_TSV = Path("data/processed/support_intent_answers.tsv")

# ✅ switched to TSV (the file you just generated)
SUPPORT_FAQ = Path("data/processed/support_faq.tsv")

OUT_BANK = Path("data/processed/response_bank.csv")


def label_intent(text: str) -> str:
    t = (text or "").lower()

    # profile/settings BEFORE billing
    if any(p in t for p in [
        "billing address", "change billing address", "update billing address",
        "shipping address", "change address", "update address", "edit address",
        "address on file",
        "profile", "account details", "contact info",
        "update email", "change email", "update phone", "change phone",
        "payment method", "update card", "change card"
    ]):
        return "account_profile"

    if any(w in t for w in ["refund", "return", "returned", "exchange", "replacement", "warranty", "cancel"]):
        return "returns_refunds"

    if any(w in t for w in ["ship", "shipping", "delivery", "tracking", "track", "arrive", "late", "delayed", "missing package"]):
        return "shipping"

    # billing = money/charges
    if any(w in t for w in ["charge", "charged", "billing", "bill", "payment", "invoice", "fee", "subscription", "price"]):
        return "billing"

    if any(w in t for w in ["login", "log in", "sign in", "password", "reset", "locked", "locked out"]):
        return "account_access"

    # greetings only if it's basically a greeting (not a long message that starts with "hi")
    if t.strip() in ["hi", "hello", "hey"] or (len(t.split()) <= 5 and any(w in t for w in ["hi", "hello", "hey"])):
        return "greetings"

    return "general_support"


def is_in_scope_support(text: str) -> bool:
    t = (text or "").lower().strip()

    # keep short greetings
    if t in {"hi", "hello", "hey"}:
        return True

    in_scope_terms = [
        # returns/refunds
        "return", "refund", "refunded", "money back", "exchange", "replacement", "return label", "label",
        # shipping/order tracking
        "order", "package", "shipping", "ship", "delivery", "delivered", "tracking", "track", "late", "missing",
        # billing/charges
        "charge", "charged", "double charge", "billing", "invoice", "receipt", "tax", "promo", "unexpected charge",
        # account access
        "login", "log in", "sign in", "password", "reset", "locked", "account",
        # account/profile
        "billing address", "change address", "update address", "payment method", "change card", "update card", "email", "phone",
        # general
        "help", "support", "customer service"
    ]
    return any(term in t for term in in_scope_terms)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip().lower().replace("\ufeff", "") for c in df.columns]
    return df


def _read_table_flexible(path: Path) -> pd.DataFrame:
    """
    Read TSV/CSV robustly.
    - If .tsv => sep="\\t"
    - If .csv => try sniffing, then common fallbacks
    """
    suffix = path.suffix.lower()

    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t", dtype=str, encoding="utf-8")

    if suffix == ".csv":
        # Try pandas' delimiter sniffing first
        try:
            return pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8")
        except Exception:
            pass

        # Fallback attempts
        for sep in [",", "\t", ";", "|"]:
            try:
                return pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8")
            except Exception:
                continue

        raise ValueError(f"Could not read {path} with common delimiters (, \\t ; |).")

    raise ValueError(f"Unsupported file type for {path} (expected .tsv or .csv)")


def main():
    if not RSICS_MSGS.exists():
        raise FileNotFoundError(f"Missing: {RSICS_MSGS}")
    if not INTENT_ANSWERS_TSV.exists():
        raise FileNotFoundError(f"Missing: {INTENT_ANSWERS_TSV}")

    rs = pd.read_csv(RSICS_MSGS).dropna(subset=["user_text"]).copy()
    print("RSICS raw rows:", len(rs))

    rs["input_text"] = rs["user_text"].astype(str).str.strip()
    rs["clean_input"] = rs["input_text"].apply(clean_text)
    rs = rs[rs["clean_input"].astype(str).str.strip().str.len() > 0].copy()
    print("RSICS usable after clean_text filter:", len(rs))

    before = len(rs)
    rs = rs[rs["input_text"].apply(is_in_scope_support)].copy()
    print("Dropped out-of-scope rows:", before - len(rs))
    print("Remaining in-scope rows:", len(rs))

    rs["intent"] = rs["input_text"].apply(label_intent)
    print("Intent counts (pre-mapping):")
    print(rs["intent"].value_counts())

    # Load TSV variants safely
    ans = pd.read_csv(INTENT_ANSWERS_TSV, sep="\t", dtype=str, encoding="utf-8")
    ans = _normalize_columns(ans)

    required = {"intent", "answer"}
    if not required.issubset(set(ans.columns)):
        raise ValueError(
            f"support_intent_answers.tsv must have columns: intent, answer "
            f"(optionally answer_id). Found: {list(ans.columns)}"
        )

    ans["intent"] = ans["intent"].astype(str).str.strip()
    ans["answer"] = ans["answer"].astype(str).str.strip()
    ans = ans.dropna(subset=["intent", "answer"]).copy()

    intent_to_answers = ans.groupby("intent")["answer"].apply(list).to_dict()
    print("Intent keys available in support_intent_answers.tsv:", sorted(intent_to_answers.keys()))

    fallback_list = intent_to_answers.get(
        "general_support",
        ["I can help with returns/refunds, shipping, billing, or account access. Which one is closest to your issue?"]
    )

    def pick_answer(intent: str) -> str:
        options = intent_to_answers.get(intent)
        if not options:
            options = fallback_list
        return random.choice(options)

    rs["response_text"] = rs["intent"].apply(pick_answer)

    # --- Add FAQ rows as extra high-quality retrieval anchors ---
    if SUPPORT_FAQ.exists():
        faq = _read_table_flexible(SUPPORT_FAQ)
        faq = _normalize_columns(faq)

        # accept either (intent,question,answer) OR (intent,input_text,response_text)
        if {"intent", "question", "answer"}.issubset(set(faq.columns)):
            pass
        elif {"intent", "input_text", "response_text"}.issubset(set(faq.columns)):
            faq = faq.rename(columns={"input_text": "question", "response_text": "answer"})
        else:
            raise ValueError(
                f"support_faq must have columns: intent,question,answer "
                f"(or intent,input_text,response_text). Found: {list(faq.columns)}"
            )

        faq = faq.dropna(subset=["intent", "question", "answer"]).copy()

        faq["input_text"] = faq["question"].astype(str).str.strip()
        faq["clean_input"] = faq["input_text"].apply(clean_text)
        faq["intent"] = faq["intent"].astype(str).str.strip()
        faq["response_text"] = faq["answer"].astype(str).str.strip()

        faq = faq[faq["clean_input"].astype(str).str.strip().str.len() > 0].copy()
        faq = faq[["input_text", "clean_input", "intent", "response_text"]]

        before = len(rs)
        rs = pd.concat([faq, rs], ignore_index=True)
        print(f"Added FAQ anchors: {len(faq)} rows (bank size {before} -> {len(rs)})")
    else:
        print(f"No FAQ file found at {SUPPORT_FAQ} (skipping FAQ anchors)")

    rs = rs.drop_duplicates(subset=["clean_input", "intent"]).reset_index(drop=True)

    OUT_BANK.parent.mkdir(parents=True, exist_ok=True)
    rs[["input_text", "clean_input", "intent", "response_text"]].to_csv(OUT_BANK, index=False)

    print(f"Saved expanded response bank: {OUT_BANK}")
    print("Rows:", len(rs))


if __name__ == "__main__":
    main()
