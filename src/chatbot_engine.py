import joblib
import numpy as np
import re
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import clean_text, sentiment_score


class ChatbotEngine:
    def __init__(self, models_dir="models"):
        self.intent_model = joblib.load(f"{models_dir}/intent_model.joblib")
        self.vectorizer = joblib.load(f"{models_dir}/tfidf_vectorizer.joblib")
        self.index = joblib.load(f"{models_dir}/response_index.joblib")
        self.table = joblib.load(f"{models_dir}/response_table.joblib")

        self.min_similarity = 0.33

        # Anchors we can retrieve against for consistent follow-up answers
        self.anchors = {
            ("returns_refunds", "start_return"): "How do I return an item?",
            ("returns_refunds", "refund_status"): "My refund hasn’t arrived yet.",
            ("shipping", "tracking"): "Where do I find my tracking number?",
            ("billing", "invoice"): "I need an invoice.",
            ("billing", "double_charge"): "I was charged twice. What should I do?",
            ("account_access", "login_help"): "I can’t log in. What should I do?",
            ("account_profile", "email"): "How do I change my email address?",
            ("account_profile", "phone"): "How do I change my phone number?",
            ("account_profile", "address"): "How do I update my address?",
            ("account_profile", "payment_method"): "How do I update my payment method?",
        }

    def _tone_prefix(self, user_text: str) -> str:
        s = sentiment_score(user_text)
        if s < -0.2:
            return "I’m sorry you’re dealing with that. "
        return ""

    def _contains_any(self, text: str, terms: list[str]) -> bool:
        t = (text or "").lower()
        return any(term in t for term in terms)

    def _retrieve_best(self, cleaned_text: str, intent: str, must_terms: list[str] | None = None):
        candidates = self.table[self.table["intent"] == intent].reset_index(drop=True)

        # If the intent slice is too small, fallback to full table
        if len(candidates) < 10:
            candidates = self.table.reset_index(drop=True)

        # Term-aware filtering (helps choose the right variant inside an intent)
        if must_terms:
            mask = candidates.apply(
                lambda r: self._contains_any(str(r.get("clean_input", "")), must_terms)
                          or self._contains_any(str(r.get("response_text", "")), must_terms),
                axis=1
            )
            filtered = candidates[mask].reset_index(drop=True)
            if len(filtered) >= 10:
                candidates = filtered

        cand_texts = candidates["clean_input"].astype(str).tolist()
        cand_vecs = self.vectorizer.transform(cand_texts)
        user_vec = self.vectorizer.transform([cleaned_text])

        sims = cosine_similarity(user_vec, cand_vecs).flatten()
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        best_reply = str(candidates.loc[best_idx, "response_text"]).strip()

        return best_reply, best_sim

    # ---------- Follow-up parsing ----------
    def _classify_followup_returns(self, text: str) -> str | None:
        t = re.sub(r"\s+", " ", (text or "").lower()).strip()

        if any(w in t for w in ["refund", "refunded", "credited", "money back", "not received", "still waiting", "where is", "not posted"]):
            return "refund_status"

        if any(w in t for w in ["return", "start a return", "return it", "send back", "send it back", "label"]):
            return "start_return"

        return None

    def _classify_followup_exchange(self, text: str) -> str | None:
        t = re.sub(r"\s+", " ", (text or "").lower()).strip()

        if any(w in t for w in ["replacement", "replace", "swap", "exchange"]):
            return "replacement"
        if any(w in t for w in ["refund", "money back"]):
            return "refund"
        return None

    def _classify_profile_choice(self, text: str) -> str | None:
        """
        Interprets follow-ups after we asked:
        'Are you updating email, phone number, address, or payment method?'
        """
        t = re.sub(r"\s+", " ", (text or "").lower()).strip()

        if any(w in t for w in ["email", "email address"]):
            return "email"
        if any(w in t for w in ["phone", "phone number", "mobile"]):
            return "phone"
        if any(w in t for w in ["address", "billing address", "shipping address"]):
            return "address"
        if any(w in t for w in ["payment method", "card", "credit card", "debit card", "update card", "change card"]):
            return "payment_method"

        return None

    def _classify_domain_choice(self, text: str) -> str | None:
        """
        Maps short category replies (e.g., 'billing', 'shipping', 'email') into an intent.
        """
        t = re.sub(r"\s+", " ", (text or "").lower()).strip()

        # Account/profile updates FIRST (so 'payment method' doesn't get mistaken for billing)
        if any(w in t for w in [
            "account profile", "profile", "contact", "contact info", "personal info",
            "update info", "update my info", "update my information",
            "email", "email address",
            "phone", "phone number",
            "address", "billing address",
            "payment method", "payment methods", "card", "credit card", "debit card"
        ]):
            return "account_profile"

        if any(w in t for w in ["shipping", "ship", "delivery", "tracking", "track", "package"]):
            return "shipping"

        if any(w in t for w in ["return", "returns", "refund", "refunds", "exchange", "replacement"]):
            return "returns_refunds"

        # Billing (charges/invoices/subscriptions; NOT generic "payment method")
        if any(w in t for w in ["billing", "bill", "charge", "charged", "invoice", "receipt", "subscription", "fee"]):
            return "billing"

        if any(w in t for w in ["login", "log in", "sign in", "password", "reset", "locked", "locked out"]):
            return "account_access"

        return None

    def _domain_clarifier(self, intent: str, user_text: str):
        """
        For short category picks like 'billing' or 'email', don't retrieve random content.
        Ask a focused follow-up instead.
        """
        if intent == "returns_refunds":
            return (
                self._tone_prefix(user_text) +
                "I can help with returns or refunds. Are you trying to start a return, or are you waiting on a refund?",
                "returns_choice"
            )

        if intent == "shipping":
            return (
                self._tone_prefix(user_text) +
                "I can help with shipping. Is this about tracking, a late package, a missing delivery, or changing your shipping address?",
                None
            )

        if intent == "billing":
            return (
                self._tone_prefix(user_text) +
                "I can help with billing. Is this a double charge, an unexpected charge, or do you need an invoice/receipt?",
                None
            )

        if intent == "account_access":
            return (
                self._tone_prefix(user_text) +
                "I can help with account access. Are you trying to log in, reset your password, or is your account locked?",
                None
            )

        if intent == "account_profile":
            # ✅ IMPORTANT: set a slot so single-word replies don't loop
            return (
                self._tone_prefix(user_text) +
                "I can help with account/profile updates. Are you updating your email, phone number, address, or payment method?",
                "profile_choice"
            )

        return (
            self._tone_prefix(user_text) +
            "I can help with returns/refunds, shipping, billing, account access, or account/profile updates. Which one do you need?",
            "domain_choice"
        )

    def respond(self, user_text: str, pending_slot: str | None = None):
        cleaned = clean_text(user_text)
        if not cleaned:
            return ("Can you rephrase that in a sentence or two so I can help?", None)

        raw_l = (user_text or "").lower()
        word_count = len(re.findall(r"\w+", raw_l))

        # Gratitude / close
        if self._contains_any(raw_l, ["thank you", "thanks", "thx", "appreciate it", "that helps", "got it"]):
            return ("You’re welcome! If you need help with anything else, just let me know.", None)

        # ---------- Handle follow-up slots first ----------
        if pending_slot == "returns_choice":
            choice = self._classify_followup_returns(user_text)
            if choice == "start_return":
                anchor_clean = clean_text(self.anchors[("returns_refunds", "start_return")])
                reply, _ = self._retrieve_best(anchor_clean, "returns_refunds", must_terms=["return", "label"])
                return (self._tone_prefix(user_text) + reply, None)

            if choice == "refund_status":
                anchor_clean = clean_text(self.anchors[("returns_refunds", "refund_status")])
                reply, _ = self._retrieve_best(anchor_clean, "returns_refunds", must_terms=["refund", "credited", "credit", "posted"])
                return (self._tone_prefix(user_text) + reply, None)

            return (
                self._tone_prefix(user_text) +
                "Just to confirm — do you want to start a return, or are you waiting on a refund?",
                "returns_choice"
            )

        if pending_slot == "exchange_choice":
            ex = self._classify_followup_exchange(user_text)
            if ex == "replacement":
                return (
                    self._tone_prefix(user_text) +
                    "Got it. If you want a replacement, the usual first step is to start a return for the item you received, "
                    "then place a new order (or contact support if your item arrived damaged/incorrect). If you tell me what happened "
                    "(wrong item, damaged, or just not what you expected), I can point you to the best option.",
                    None
                )
            if ex == "refund":
                return (
                    self._tone_prefix(user_text) +
                    "Understood. If you’ve already sent the item back, refunds usually post after the return is received and processed. "
                    "If you haven’t started the return yet, you’ll typically begin from your order page and choose the return/refund option. "
                    "If you share whether the item has already been returned, I can give the right next step.",
                    None
                )

            return (self._tone_prefix(user_text) + "Just to confirm — do you want a replacement, or a refund?", "exchange_choice")

        if pending_slot == "profile_choice":
            pc = self._classify_profile_choice(user_text)
            if pc == "email":
                anchor_clean = clean_text(self.anchors[("account_profile", "email")])
                reply, _ = self._retrieve_best(anchor_clean, "account_profile", must_terms=["email"])
                return (self._tone_prefix(user_text) + reply, None)

            if pc == "phone":
                anchor_clean = clean_text(self.anchors[("account_profile", "phone")])
                reply, _ = self._retrieve_best(anchor_clean, "account_profile", must_terms=["phone"])
                return (self._tone_prefix(user_text) + reply, None)

            if pc == "address":
                anchor_clean = clean_text(self.anchors[("account_profile", "address")])
                reply, _ = self._retrieve_best(anchor_clean, "account_profile", must_terms=["address"])
                return (self._tone_prefix(user_text) + reply, None)

            if pc == "payment_method":
                anchor_clean = clean_text(self.anchors[("account_profile", "payment_method")])
                reply, _ = self._retrieve_best(anchor_clean, "account_profile", must_terms=["card", "payment"])
                return (self._tone_prefix(user_text) + reply, None)

            return (
                self._tone_prefix(user_text) +
                "Got it — are you updating your email, phone number, address, or payment method?",
                "profile_choice"
            )

        if pending_slot == "domain_choice":
            forced = self._classify_domain_choice(user_text)
            if forced:
                return self._domain_clarifier(forced, user_text)

            return (
                self._tone_prefix(user_text) +
                "Which one is closest: returns/refunds, shipping, billing, account access, or account/profile updates?",
                "domain_choice"
            )

        # ---------- Short category picks (even if we didn't ask first) ----------
        if word_count <= 3:
            forced = self._classify_domain_choice(user_text)
            if forced:
                return self._domain_clarifier(forced, user_text)

        # ---------- High-signal overrides ----------
        # Refund timing after a return shipment
        if (self._contains_any(raw_l, ["sent it back", "sent back", "shipped it back", "returned it", "i returned"]) and
                self._contains_any(raw_l, ["money", "refund", "refunded", "credit", "credited", "not posted", "haven’t gotten"])):
            anchor_clean = clean_text(self.anchors[("returns_refunds", "refund_status")])
            reply, _ = self._retrieve_best(anchor_clean, "returns_refunds", must_terms=["refund", "credited", "credit", "posted"])
            return (self._tone_prefix(user_text) + reply, None)

        # Exchange intent: ask replacement vs refund
        if self._contains_any(raw_l, ["exchange", "replacement", "replace", "swap"]):
            return (
                self._tone_prefix(user_text) +
                "I can help with that — do you want a replacement, or do you prefer a refund?",
                "exchange_choice"
            )

        # ---------- Normal intent detection ----------
        intent = self.intent_model.predict([cleaned])[0]

        # Keyword guardrails
        if self._contains_any(raw_l, ["tracking", "track", "tracking info", "tracking number", "track package", "track my package"]):
            intent = "shipping"

        if self._contains_any(raw_l, [
            "update my phone", "change my phone", "update phone", "change phone", "phone number", "my phone number",
            "update my email", "change my email", "update email", "change email", "email address",
            "update my information", "update my info", "update my account", "contact info", "personal info",
            "update address", "change address", "edit address", "billing address",
            "payment method", "update card", "change card"
        ]):
            intent = "account_profile"

        if self._contains_any(raw_l, ["charged", "charge", "charged twice", "double charge", "invoice", "receipt"]) and intent == "account_profile":
            intent = "billing"

        # Retrieval
        reply, sim = self._retrieve_best(cleaned, intent)

        # Low confidence
        if (not reply) or (sim < self.min_similarity):
            if intent in {"returns_refunds", "shipping", "billing", "account_access", "account_profile"}:
                return self._domain_clarifier(intent, user_text)

            return (
                self._tone_prefix(user_text) +
                "I can help with returns/refunds, shipping, billing, account access, or account/profile updates. Which one do you need?",
                "domain_choice"
            )

        return (self._tone_prefix(user_text) + reply, None)
