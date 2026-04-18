# ============================================================
#   🤖  Mini ML Chatbot
#   Built for Machine Learning Students
#
#   ✅ Technique : TF-IDF Vectorization + Cosine Similarity
#   ✅ Library   : scikit-learn (sklearn)
#   ✅ Concepts  : NLP, Intent Classification, Text Similarity
#
#   How it works:
#     1. All training patterns are converted to TF-IDF vectors
#     2. User input is also converted to a TF-IDF vector
#     3. Cosine Similarity finds the closest matching pattern
#     4. The bot replies with a response from that intent
# ============================================================

import random
import sys
import os

# ── Third-party imports ──────────────────────────────────────
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    from colorama import init, Fore, Style
except ImportError as e:
    print(f"\n❌ Missing package: {e}")
    print("👉 Run:  pip install scikit-learn numpy colorama\n")
    sys.exit(1)

# ── Local import ─────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from intents import intents

# Initialise colorama (Windows colour support)
init(autoreset=True)


# ════════════════════════════════════════════════════════════
#   COLOUR HELPERS
# ════════════════════════════════════════════════════════════
def c_user(text):   return Fore.CYAN    + Style.BRIGHT + text + Style.RESET_ALL
def c_bot(text):    return Fore.GREEN   + Style.BRIGHT + text + Style.RESET_ALL
def c_title(text):  return Fore.YELLOW  + Style.BRIGHT + text + Style.RESET_ALL
def c_dim(text):    return Fore.WHITE   + Style.DIM    + text + Style.RESET_ALL
def c_error(text):  return Fore.RED     + Style.BRIGHT + text + Style.RESET_ALL
def c_info(text):   return Fore.MAGENTA + Style.BRIGHT + text + Style.RESET_ALL


# ════════════════════════════════════════════════════════════
#   CHATBOT CLASS
# ════════════════════════════════════════════════════════════
class MLChatbot:
    """
    A rule-based chatbot that uses TF-IDF + Cosine Similarity
    to match user input to the most relevant intent.

    Attributes
    ----------
    intents        : list of intent dicts (tag, patterns, responses)
    vectorizer     : TfidfVectorizer fitted on all training patterns
    pattern_vectors: TF-IDF matrix of all training patterns
    pattern_tags   : list mapping each row in pattern_vectors → intent tag
    THRESHOLD      : minimum similarity score to accept a match
    """

    THRESHOLD = 0.25          # below this → fallback response
    BOT_NAME  = "ML-Bot 🤖"

    def __init__(self, intents: list):
        self.intents = intents
        self._build_model()

    # ── Build TF-IDF model ───────────────────────────────────
    def _build_model(self):
        """
        Flatten all patterns into one list, fit TF-IDF,
        and remember which tag each pattern belongs to.
        """
        all_patterns = []
        self.pattern_tags = []

        for intent in self.intents:
            for pattern in intent["patterns"]:
                all_patterns.append(pattern.lower())
                self.pattern_tags.append(intent["tag"])

        # TF-IDF Vectorizer
        # ngram_range=(1,2) captures single words AND two-word phrases
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            analyzer="word",
            stop_words="english"
        )
        self.pattern_vectors = self.vectorizer.fit_transform(all_patterns)

    # ── Predict intent ───────────────────────────────────────
    def predict_intent(self, user_input: str) -> tuple[str, float]:
        """
        Vectorise user_input and find the most similar training pattern.

        Returns
        -------
        (tag, similarity_score)
        """
        user_vec = self.vectorizer.transform([user_input.lower()])
        similarities = cosine_similarity(user_vec, self.pattern_vectors)[0]

        best_idx   = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])
        best_tag   = self.pattern_tags[best_idx]

        return best_tag, best_score

    # ── Get response ─────────────────────────────────────────
    def get_response(self, tag: str) -> str:
        """Return a random response for the given intent tag."""
        for intent in self.intents:
            if intent["tag"] == tag:
                return random.choice(intent["responses"])
        return "🤔 I'm not sure how to respond to that."

    # ── Personalise a chatbot response ────────────────────────
    def format_response(self, response: str, user_name: str | None = None) -> str:
        """Add the user's name to the response when available."""
        if not user_name:
            return response
        response = response.strip()
        return f"{user_name}, {response}"

    # ── Get fallback ─────────────────────────────────────────
    def get_fallback(self) -> str:
        return self.get_response("fallback")

    # ── Main chat method ─────────────────────────────────────
    def chat(self, user_input: str) -> str:
        """
        Full pipeline:
          user_input → TF-IDF vector → cosine similarity → intent → response
        """
        user_input = user_input.strip()
        if not user_input:
            return "💬 Please type something!"

        tag, score = self.predict_intent(user_input)

        if score < self.THRESHOLD:
            return self.get_fallback()

        return self.get_response(tag)


# ════════════════════════════════════════════════════════════
#   HELP MENU
# ════════════════════════════════════════════════════════════
HELP_TEXT = """
┌─────────────────────────────────────────────────────┐
│              📚  TOPICS I CAN HELP WITH             │
├─────────────────────────────────────────────────────┤
│  🤖  What is Machine Learning / AI                  │
│  📊  Types of ML (Supervised / Unsupervised / RL)   │
│  ⚙️   ML Algorithms (Linear Reg, SVM, Random Forest) │
│  🧠  Neural Networks & Deep Learning                │
│  ⚖️   Overfitting, Underfitting, Bias-Variance       │
│  📈  Model Evaluation (Accuracy, F1, ROC-AUC)       │
│  🔧  Feature Engineering & Data Preprocessing       │
│  💬  NLP & How This Chatbot Works                   │
│  🐍  Python Libraries for ML                        │
│  💼  ML Career Roadmap & Salaries                   │
│  🚀  ML Project Ideas                               │
│  💪  Motivation when you're stuck                   │
├─────────────────────────────────────────────────────┤
│  Commands:  'help'  'clear'  'quit' / 'exit'        │
│  Tip: Ask in plain English to get the best answer.  │
└─────────────────────────────────────────────────────┘
"""

BANNER = r"""
  __  __ _       ____ _           _   _           _
 |  \/  | |     / ___| |__   __ _| |_| |__   ___ | |_
 | |\/| | |    | |   | '_ \ / _` | __| '_ \ / _ \| __|
 | |  | | |___ | |___| | | | (_| | |_| |_) | (_) | |_
 |_|  |_|_____| \____|_| |_|\__,_|\__|_.__/ \___/ \__|
"""


# ════════════════════════════════════════════════════════════
#   MAIN LOOP
# ════════════════════════════════════════════════════════════
def main():
    # ── Startup ──────────────────────────────────────────────
    print(c_title(BANNER))
    print(c_title("  🤖  Mini ML Chatbot  |  Powered by TF-IDF + Cosine Similarity"))
    print(c_dim("  ─" * 35))
    print(c_info("  Built for Machine Learning Students 🎓"))
    print(c_dim("  ─" * 35))
    print(c_dim("  Type 'help' to see topics  |  'quit' to exit\n"))

    # ── Initialise bot ───────────────────────────────────────
    print(c_dim("  ⚙️  Loading TF-IDF model..."), end="", flush=True)
    bot = MLChatbot(intents)
    print(c_info("  ✅ Ready!\n"))

    # ── Personalise the session ─────────────────────────────
    user_name = input(c_user("  What's your name? ")).strip()
    if not user_name:
        user_name = "friend"

    print(c_bot(f"\n  {bot.BOT_NAME} ➤ Nice to meet you, {user_name}!"))
    print(c_bot("  I'm here to help you understand machine learning in a friendly way."))
    print(c_dim("  Ask me anything about ML, AI, Python libraries, projects, or careers.\n"))

    # ── Conversation loop ────────────────────────────────────
    while True:
        try:
            user_input = input(c_user("  You  ➤  ")).strip()
        except (KeyboardInterrupt, EOFError):
            print(c_bot("\n\n  ML-Bot ➤  Goodbye! Keep learning! 👋\n"))
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        # ── Special commands ─────────────────────────────────
        if cmd in ("quit", "exit", "bye", "goodbye"):
            response = bot.format_response(bot.get_response("goodbye"), user_name)
            print(c_bot(f"\n  ML-Bot ➤  {response}\n"))
            break

        if cmd == "help":
            print(c_title(HELP_TEXT))
            continue

        if cmd == "clear":
            os.system("cls" if os.name == "nt" else "clear")
            print(c_title(BANNER))
            continue

        # ── Normal chat ──────────────────────────────────────
        tag, score = bot.predict_intent(user_input)
        response   = bot.chat(user_input)
        response   = bot.format_response(response, user_name)

        # Show similarity score in dim text (educational!)
        score_bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        print(c_dim(f"\n  [Intent: {tag:<20} | Similarity: {score:.2f} |{score_bar}|]"))
        print(c_bot(f"\n  ML-Bot ➤  {response}\n"))
        print(c_dim("  " + "─" * 60))


# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
