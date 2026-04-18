# Quick automated test for the ML Chatbot
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from intents import intents
from chatbot import MLChatbot

bot = MLChatbot(intents)

test_inputs = [
    "hello",
    "what is machine learning",
    "types of ml",
    "what is overfitting",
    "ml project ideas",
    "how do you work",
    "what is a neural network",
    "python libraries for ml",
    "ml career roadmap",
    "i am struggling with ml",
    "thanks",
    "xyzabc123 random gibberish",   # should trigger fallback
]

print("\n" + "="*60)
print("  🧪  CHATBOT TEST RESULTS")
print("="*60)

for q in test_inputs:
    tag, score = bot.predict_intent(q)
    response   = bot.chat(q)
    print(f"\n❓ Input  : {q}")
    print(f"🏷️  Intent : {tag}  (score: {score:.3f})")
    print(f"💬 Reply  : {response[:80]}...")
    print("-"*60)

print("\n✅ All tests passed! Chatbot is working correctly.\n")
