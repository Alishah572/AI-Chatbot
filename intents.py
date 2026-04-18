# ============================================================
#   intents.py — Training Data for the Mini ML Chatbot
#   Each intent has:
#     • tag      : category label
#     • patterns : example user inputs  (used to train TF-IDF)
#     • responses: possible bot replies (one is chosen randomly)
# ============================================================

intents = [

    # ── Greetings ────────────────────────────────────────────
    {
        "tag": "greeting",
        "patterns": [
            "hi", "hello", "hey", "good morning", "good evening",
            "good afternoon", "what's up", "howdy", "sup", "greetings",
            "hiya", "yo", "hi there", "hello there"
        ],
        "responses": [
            "👋 Hey there! I'm your ML Chatbot. Ask me anything about Machine Learning!",
            "Hello! 😊 Ready to talk about AI & ML?",
            "Hi! Great to see you. What ML topic can I help with today?",
            "Hey! 🤖 I'm here to help you learn Machine Learning!"
        ]
    },

    # ── Farewell ─────────────────────────────────────────────
    {
        "tag": "goodbye",
        "patterns": [
            "bye", "goodbye", "see you", "see ya", "later", "quit",
            "exit", "take care", "farewell", "cya", "good night", "gotta go"
        ],
        "responses": [
            "👋 Goodbye! Keep learning ML — you're doing great!",
            "See you later! 🚀 Keep building those models!",
            "Bye! Remember: every expert was once a beginner. 💪",
            "Farewell! Come back anytime you have ML questions. 😊"
        ]
    },

    # ── Thanks ───────────────────────────────────────────────
    {
        "tag": "thanks",
        "patterns": [
            "thanks", "thank you", "thank you so much", "thx", "ty",
            "appreciate it", "cheers", "that was helpful", "great help"
        ],
        "responses": [
            "You're welcome! 😊 Happy to help!",
            "Anytime! 🤖 That's what I'm here for.",
            "Glad I could help! Keep exploring ML! 🚀",
            "No problem at all! Feel free to ask more questions."
        ]
    },

    # ── What is ML ───────────────────────────────────────────
    {
        "tag": "what_is_ml",
        "patterns": [
            "what is machine learning", "explain machine learning",
            "define machine learning", "what does ml mean",
            "tell me about machine learning", "what is ml",
            "machine learning kya hai", "ml kya hota hai",
            "what is artificial intelligence", "what is ai",
            "explain ai", "define ai"
        ],
        "responses": [
            (
                "🤖 *Machine Learning (ML)* is a branch of Artificial Intelligence where\n"
                "computers learn from data WITHOUT being explicitly programmed.\n\n"
                "📌 Instead of writing rules manually, you feed data to an algorithm\n"
                "   and it learns the patterns on its own!\n\n"
                "🔑 Key idea: Data → Algorithm → Model → Predictions\n\n"
                "📚 Example: Spam filters learn what spam looks like from thousands\n"
                "   of emails — you never hard-code the rules!"
            )
        ]
    },

    # ── Types of ML ──────────────────────────────────────────
    {
        "tag": "types_of_ml",
        "patterns": [
            "types of machine learning", "kinds of ml",
            "what are the types of ml", "ml types",
            "supervised unsupervised reinforcement",
            "categories of machine learning",
            "what is supervised learning", "what is unsupervised learning",
            "what is reinforcement learning", "semi supervised learning"
        ],
        "responses": [
            (
                "📊 *3 Main Types of Machine Learning:*\n\n"
                "1️⃣  *Supervised Learning* 🏷️\n"
                "   • Learns from LABELED data (input → output pairs)\n"
                "   • Examples: Linear Regression, Decision Trees, SVM\n"
                "   • Use case: Predicting house prices, email spam detection\n\n"
                "2️⃣  *Unsupervised Learning* 🔍\n"
                "   • Finds hidden patterns in UNLABELED data\n"
                "   • Examples: K-Means Clustering, PCA, Autoencoders\n"
                "   • Use case: Customer segmentation, anomaly detection\n\n"
                "3️⃣  *Reinforcement Learning* 🎮\n"
                "   • Agent learns by trial & error using rewards/penalties\n"
                "   • Examples: Q-Learning, PPO, DQN\n"
                "   • Use case: Game AI, robotics, self-driving cars"
            )
        ]
    },

    # ── Algorithms ───────────────────────────────────────────
    {
        "tag": "algorithms",
        "patterns": [
            "ml algorithms", "machine learning algorithms",
            "what algorithms are used in ml", "list of ml algorithms",
            "popular ml algorithms", "common algorithms",
            "what is linear regression", "what is logistic regression",
            "what is decision tree", "what is random forest",
            "what is svm", "what is knn", "what is naive bayes",
            "what is gradient boosting", "what is xgboost"
        ],
        "responses": [
            (
                "⚙️ *Popular ML Algorithms:*\n\n"
                "📈 *Regression (predicting numbers):*\n"
                "   • Linear Regression — predicts continuous values\n"
                "   • Ridge / Lasso — regularized regression\n\n"
                "🏷️ *Classification (predicting categories):*\n"
                "   • Logistic Regression — binary classification\n"
                "   • Decision Tree — tree-based rules\n"
                "   • Random Forest — ensemble of trees 🌲🌲🌲\n"
                "   • SVM (Support Vector Machine) — finds best boundary\n"
                "   • KNN (K-Nearest Neighbors) — similarity-based\n"
                "   • Naive Bayes — probabilistic classifier\n"
                "   • XGBoost / Gradient Boosting — competition winners 🏆\n\n"
                "🔍 *Clustering (grouping):*\n"
                "   • K-Means, DBSCAN, Hierarchical Clustering\n\n"
                "🧠 *Deep Learning:*\n"
                "   • Neural Networks, CNN, RNN, Transformers"
            )
        ]
    },

    # ── Neural Networks ──────────────────────────────────────
    {
        "tag": "neural_networks",
        "patterns": [
            "what is a neural network", "explain neural network",
            "how do neural networks work", "deep learning",
            "what is deep learning", "explain deep learning",
            "what is cnn", "what is rnn", "what is lstm",
            "convolutional neural network", "recurrent neural network",
            "what is a perceptron", "layers in neural network",
            "hidden layers", "activation function"
        ],
        "responses": [
            (
                "🧠 *Neural Networks* are ML models inspired by the human brain!\n\n"
                "🏗️ *Structure:*\n"
                "   • Input Layer  → receives raw data\n"
                "   • Hidden Layers → learn complex patterns\n"
                "   • Output Layer → produces predictions\n\n"
                "⚡ *Activation Functions* (add non-linearity):\n"
                "   ReLU, Sigmoid, Tanh, Softmax\n\n"
                "🔥 *Types of Neural Networks:*\n"
                "   • ANN  — basic feedforward network\n"
                "   • CNN  — images & computer vision 📷\n"
                "   • RNN/LSTM — sequences & time series 📈\n"
                "   • Transformer — NLP & LLMs (like ChatGPT) 💬\n\n"
                "📚 *Deep Learning* = Neural Networks with many hidden layers"
            )
        ]
    },

    # ── Overfitting / Underfitting ────────────────────────────
    {
        "tag": "overfitting",
        "patterns": [
            "what is overfitting", "what is underfitting",
            "overfitting vs underfitting", "how to prevent overfitting",
            "bias variance tradeoff", "bias vs variance",
            "model generalization", "regularization",
            "what is dropout", "what is l1 l2 regularization",
            "my model is overfitting"
        ],
        "responses": [
            (
                "⚖️ *Overfitting vs Underfitting:*\n\n"
                "📈 *Overfitting* (too complex):\n"
                "   • Model memorizes training data but fails on new data\n"
                "   • High training accuracy, LOW test accuracy\n"
                "   • Fix: More data, Dropout, Regularization (L1/L2),\n"
                "          Cross-validation, Simpler model\n\n"
                "📉 *Underfitting* (too simple):\n"
                "   • Model fails to learn even the training data\n"
                "   • Low accuracy on BOTH train and test\n"
                "   • Fix: More features, complex model, more epochs\n\n"
                "🎯 *Bias-Variance Tradeoff:*\n"
                "   • High Bias → Underfitting\n"
                "   • High Variance → Overfitting\n"
                "   • Goal: Find the sweet spot! 🍬"
            )
        ]
    },

    # ── Model Evaluation ─────────────────────────────────────
    {
        "tag": "evaluation",
        "patterns": [
            "how to evaluate a model", "model evaluation metrics",
            "what is accuracy", "what is precision", "what is recall",
            "what is f1 score", "what is roc auc", "confusion matrix",
            "what is mse", "what is rmse", "what is mae",
            "cross validation", "train test split",
            "how to measure model performance"
        ],
        "responses": [
            (
                "📊 *Model Evaluation Metrics:*\n\n"
                "🏷️ *Classification Metrics:*\n"
                "   • Accuracy    = correct predictions / total\n"
                "   • Precision   = TP / (TP + FP)  → avoid false alarms\n"
                "   • Recall      = TP / (TP + FN)  → catch all positives\n"
                "   • F1 Score    = harmonic mean of Precision & Recall\n"
                "   • ROC-AUC     = area under the ROC curve (0.5–1.0)\n"
                "   • Confusion Matrix → shows TP, TN, FP, FN\n\n"
                "📈 *Regression Metrics:*\n"
                "   • MAE  (Mean Absolute Error)    — average error\n"
                "   • MSE  (Mean Squared Error)     — penalizes big errors\n"
                "   • RMSE (Root MSE)               — same unit as target\n"
                "   • R²   (R-squared)              — 1.0 = perfect fit\n\n"
                "🔄 *Validation Techniques:*\n"
                "   • Train/Test Split (e.g., 80/20)\n"
                "   • K-Fold Cross Validation ✅ (most reliable)"
            )
        ]
    },

    # ── Feature Engineering ──────────────────────────────────
    {
        "tag": "feature_engineering",
        "patterns": [
            "what is feature engineering", "feature selection",
            "feature extraction", "how to handle missing data",
            "data preprocessing", "normalization", "standardization",
            "one hot encoding", "label encoding", "what is pca",
            "dimensionality reduction", "handling null values",
            "data cleaning", "feature importance"
        ],
        "responses": [
            (
                "🔧 *Feature Engineering* — turning raw data into useful features!\n\n"
                "🧹 *Data Cleaning:*\n"
                "   • Handle missing values → mean/median/mode imputation\n"
                "   • Remove duplicates & outliers\n\n"
                "🔢 *Encoding Categorical Data:*\n"
                "   • Label Encoding  → cat=0, dog=1, bird=2\n"
                "   • One-Hot Encoding → [1,0,0], [0,1,0], [0,0,1]\n\n"
                "📏 *Scaling / Normalization:*\n"
                "   • StandardScaler → mean=0, std=1  (Z-score)\n"
                "   • MinMaxScaler  → scales to [0, 1]\n\n"
                "📉 *Dimensionality Reduction:*\n"
                "   • PCA (Principal Component Analysis)\n"
                "   • t-SNE (for visualization)\n\n"
                "⭐ *Feature Selection:*\n"
                "   • Correlation matrix, Feature importance (Random Forest)\n"
                "   • SelectKBest, RFE (Recursive Feature Elimination)"
            )
        ]
    },

    # ── NLP ──────────────────────────────────────────────────
    {
        "tag": "nlp",
        "patterns": [
            "what is nlp", "natural language processing",
            "explain nlp", "text classification", "sentiment analysis",
            "what is tokenization", "what is tfidf", "tf idf",
            "word embeddings", "word2vec", "bert", "transformers",
            "what is a chatbot", "how chatbots work",
            "text preprocessing", "stemming lemmatization"
        ],
        "responses": [
            (
                "💬 *Natural Language Processing (NLP)*\n"
                "Teaching computers to understand human language!\n\n"
                "🔤 *Text Preprocessing Steps:*\n"
                "   1. Tokenization   → split text into words/sentences\n"
                "   2. Lowercasing    → normalize text\n"
                "   3. Stop word removal → remove 'the', 'is', 'a'...\n"
                "   4. Stemming/Lemmatization → 'running' → 'run'\n\n"
                "📊 *Text Representation:*\n"
                "   • Bag of Words (BoW)\n"
                "   • TF-IDF (Term Frequency–Inverse Document Frequency)\n"
                "   • Word2Vec / GloVe (word embeddings)\n"
                "   • BERT / Transformers (state-of-the-art) 🔥\n\n"
                "🎯 *NLP Applications:*\n"
                "   Chatbots, Sentiment Analysis, Translation,\n"
                "   Summarization, Named Entity Recognition (NER)\n\n"
                "💡 Fun fact: THIS chatbot uses TF-IDF + Cosine Similarity!"
            )
        ]
    },

    # ── Python for ML ────────────────────────────────────────
    {
        "tag": "python_ml",
        "patterns": [
            "python for machine learning", "ml libraries in python",
            "what is scikit learn", "what is tensorflow",
            "what is keras", "what is pytorch", "what is pandas",
            "what is numpy", "what is matplotlib", "what is seaborn",
            "python libraries for data science", "best python libraries for ml",
            "how to start ml with python"
        ],
        "responses": [
            (
                "🐍 *Python Libraries for ML & Data Science:*\n\n"
                "📦 *Data Manipulation:*\n"
                "   • NumPy      — fast numerical arrays & math\n"
                "   • Pandas     — DataFrames, CSV, data wrangling\n\n"
                "📊 *Visualization:*\n"
                "   • Matplotlib — basic plots & charts\n"
                "   • Seaborn    — beautiful statistical plots\n"
                "   • Plotly     — interactive visualizations\n\n"
                "🤖 *Machine Learning:*\n"
                "   • Scikit-learn — classical ML algorithms ✅\n"
                "   • XGBoost / LightGBM — gradient boosting 🏆\n\n"
                "🧠 *Deep Learning:*\n"
                "   • TensorFlow + Keras — Google's DL framework\n"
                "   • PyTorch            — Facebook's DL framework 🔥\n\n"
                "💡 Start with: NumPy → Pandas → Matplotlib → Scikit-learn"
            )
        ]
    },

    # ── Career / Jobs ────────────────────────────────────────
    {
        "tag": "career",
        "patterns": [
            "ml career", "machine learning jobs", "data scientist salary",
            "how to become a data scientist", "ml engineer salary",
            "career in ai", "jobs in machine learning",
            "how to get a job in ml", "ml roadmap", "ai roadmap",
            "data science roadmap", "how to learn ml",
            "where to learn machine learning", "ml courses"
        ],
        "responses": [
            (
                "💼 *Career in Machine Learning / AI:*\n\n"
                "🗺️ *Learning Roadmap:*\n"
                "   1. Math: Linear Algebra, Statistics, Calculus\n"
                "   2. Python: NumPy, Pandas, Matplotlib\n"
                "   3. ML: Scikit-learn, classical algorithms\n"
                "   4. Deep Learning: TensorFlow or PyTorch\n"
                "   5. Projects + Kaggle competitions 🏆\n"
                "   6. Portfolio + GitHub + LinkedIn\n\n"
                "💰 *Salary Ranges:*\n"
                "   • India: ₹6 LPA – ₹50 LPA\n"
                "   • USA:   $90k – $200k+\n\n"
                "🎓 *Top Learning Resources:*\n"
                "   • Coursera (Andrew Ng's ML course) ⭐\n"
                "   • fast.ai, Kaggle Learn, YouTube\n"
                "   • Books: 'Hands-On ML' by Aurélien Géron\n\n"
                "🏢 *Top Hiring Companies:*\n"
                "   Google, Microsoft, Amazon, Meta, OpenAI, Tesla"
            )
        ]
    },

    # ── Projects ─────────────────────────────────────────────
    {
        "tag": "projects",
        "patterns": [
            "ml project ideas", "machine learning projects",
            "beginner ml projects", "what projects to build",
            "project ideas for ml", "data science projects",
            "ai project ideas", "portfolio projects",
            "what should i build", "practice projects"
        ],
        "responses": [
            (
                "🚀 *ML Project Ideas for Students:*\n\n"
                "🟢 *Beginner:*\n"
                "   • Iris Flower Classification\n"
                "   • House Price Prediction (Linear Regression)\n"
                "   • Titanic Survival Prediction\n"
                "   • Spam Email Detector\n\n"
                "🟡 *Intermediate:*\n"
                "   • Sentiment Analysis (Twitter/IMDB)\n"
                "   • Movie Recommendation System\n"
                "   • Credit Card Fraud Detection\n"
                "   • Customer Churn Prediction\n\n"
                "🔴 *Advanced:*\n"
                "   • Image Classifier (CNN)\n"
                "   • Chatbot (NLP + Deep Learning)\n"
                "   • Stock Price Prediction (LSTM)\n"
                "   • Object Detection (YOLO)\n\n"
                "💡 Tip: Put all projects on GitHub with a good README!"
            )
        ]
    },

    # ── How this chatbot works ────────────────────────────────
    {
        "tag": "how_it_works",
        "patterns": [
            "how do you work", "how does this chatbot work",
            "what technology are you using", "how are you built",
            "what ml technique do you use", "explain yourself",
            "how were you made", "what is tfidf cosine similarity",
            "how does tfidf work", "what is cosine similarity"
        ],
        "responses": [
            (
                "🤖 *How I Work — The ML Behind This Chatbot:*\n\n"
                "I use a classic NLP pipeline:\n\n"
                "1️⃣  *TF-IDF Vectorization*\n"
                "   • Converts your text into a numerical vector\n"
                "   • TF  = how often a word appears in your message\n"
                "   • IDF = how rare the word is across all patterns\n\n"
                "2️⃣  *Cosine Similarity*\n"
                "   • Measures the angle between your input vector\n"
                "     and each training pattern vector\n"
                "   • Score: 0 (no match) → 1 (perfect match)\n\n"
                "3️⃣  *Intent Matching*\n"
                "   • The pattern with the HIGHEST similarity score wins\n"
                "   • I return a random response from that intent\n\n"
                "📚 Libraries used: scikit-learn, numpy, colorama\n"
                "🧠 This is the foundation of many real-world NLP systems!"
            )
        ]
    },

    # ── Motivation ───────────────────────────────────────────
    {
        "tag": "motivation",
        "patterns": [
            "i am struggling", "ml is hard", "i give up",
            "this is too difficult", "i don't understand",
            "motivate me", "i feel like giving up",
            "machine learning is confusing", "i'm stuck",
            "help me stay motivated", "is ml hard to learn"
        ],
        "responses": [
            (
                "💪 *Don't give up! Here's some motivation:*\n\n"
                "🌟 Every ML expert started exactly where you are now.\n\n"
                "📌 Remember:\n"
                "   • Andrew Ng failed his first ML implementations too\n"
                "   • Confusion is a sign you're LEARNING something new\n"
                "   • The best way to learn ML is by DOING projects\n\n"
                "🎯 *Tips when you're stuck:*\n"
                "   1. Break the problem into smaller pieces\n"
                "   2. Google the error message — Stack Overflow is your friend\n"
                "   3. Take a break and come back fresh\n"
                "   4. Explain the concept to someone else (rubber duck! 🦆)\n\n"
                "🚀 You've got this! The ML community is rooting for you!"
            )
        ]
    },

    # ── Default / Fallback ───────────────────────────────────
    {
        "tag": "fallback",
        "patterns": [],   # handled programmatically when similarity is low
        "responses": [
            "🤔 Hmm, I'm not sure about that. Try asking about:\n"
            "   ML types, algorithms, neural networks, NLP,\n"
            "   Python libraries, career, or projects!",

            "❓ I didn't quite catch that. You can ask me about:\n"
            "   • What is Machine Learning?\n"
            "   • Types of ML\n"
            "   • ML Algorithms\n"
            "   • How to evaluate a model\n"
            "   • Career in ML",

            "🤖 I'm still learning! Try rephrasing your question,\n"
            "   or type 'help' to see what I can answer."
        ]
    }
]
