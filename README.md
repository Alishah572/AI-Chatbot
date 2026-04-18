# AI Chatbot

A warm and approachable Machine Learning chatbot built using Python, `scikit-learn`, and `numpy`.

This chatbot is designed for students who want quick, human-friendly answers about Machine Learning, AI, Python libraries, and project ideas.

---

## What it does

- Uses **TF-IDF** to convert user text into numeric vectors
- Uses **Cosine Similarity** to find the best matching intent pattern
- Returns a friendly reply from a matching intent
- Falls back gracefully when the question is unclear

## Features

- Personalized startup greeting
- Topics include:
  - Machine Learning basics
  - Types of ML
  - Algorithms
  - Neural networks and deep learning
  - Overfitting and underfitting
  - Model evaluation
  - Feature engineering
  - NLP concepts
  - Python libraries for ML
  - Career advice and project ideas
- Command support:
  - `help` — show available topics
  - `clear` — clear the console
  - `quit` / `exit` — end the chat

## Requirements

- Python 3.8+
- scikit-learn
- numpy
- colorama

## Install dependencies

```powershell
pip install scikit-learn numpy colorama
```

## Run the chatbot

From the `AI Chatbot` folder:

```powershell
python chatbot.py
```

Or double-click `run_chatbot.bat` on Windows.

## How it works

1. The project loads training data from `intents.py`.
2. All example patterns are converted into TF-IDF vectors.
3. When the user types a question, the same TF-IDF process is applied.
4. Cosine similarity finds the closest matching training pattern.
5. The chatbot replies with a random response from that intent.

## Project files

- `chatbot.py` — main chatbot application
- `intents.py` — intent definitions, patterns, and replies
- `run_chatbot.bat` — Windows batch file to launch the chatbot
- `test_chatbot.py` — simple smoke test for intent matching

## Customizing the chatbot

To teach the bot new phrases or topics:

1. Open `intents.py`
2. Add or update an intent dictionary:
   - `tag`: unique identifier
   - `patterns`: example user queries
   - `responses`: friendly replies
3. Save and re-run `chatbot.py`

Example intent structure:

```python
{
    "tag": "new_topic",
    "patterns": [
        "tell me about X",
        "what is X",
    ],
    "responses": [
        "Here is a friendly explanation of X.",
        "I can help explain X in simple terms."
    ]
}
```

## Notes

- The chatbot is not a full conversational AI; it matches inputs to known intent examples.
- For best results, ask clear questions about Machine Learning topics.

---

## Improvements added

- A more personal welcome experience
- Clearer human-friendly instructions and guidance
- A friendly, motivating tone for students learning ML

Enjoy learning with your ML chatbot! 🚀
