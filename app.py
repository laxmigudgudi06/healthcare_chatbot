import sys
import faiss
import pickle
import numpy as np
import random
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QTextEdit,
    QLineEdit, QPushButton, QLabel
)
from sentence_transformers import SentenceTransformer
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load FAISS index + data
index = faiss.read_index("faiss_index.bin")

with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# ------------------------
# SEARCH FUNCTION
# ------------------------
def search(query, k=3):
    query_embedding = model.encode([query]).astype('float32')
    distances, indices = index.search(query_embedding, k)
    return [chunks[i] for i in indices[0]]

# ------------------------
# RESPONSE GENERATOR
# ------------------------
def generate_answer(results):
    answers = []
    for r in results:
        if "A:" in r:
            answers.append(r.split("A:")[1].strip())
    return " ".join(answers[:2])

# ------------------------
# TEST AGENT FUNCTIONS
# ------------------------
def get_synonyms(word):
    synonyms = []
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonyms.append(lemma.name())
    return list(set(synonyms))

def generate_tricky_question(question):
    words = word_tokenize(question)
    new_words = []
    for word in words:
        syns = get_synonyms(word)
        if syns:
            new_words.append(random.choice(syns))
        else:
            new_words.append(word)
    return " ".join(new_words)

def generate_worst_case(question):
    patterns = [
        question.lower(),
        question.upper(),
        question.replace(" ", ""),
        "??? " + question,
        question + " please explain",
        "I am confused " + question,
        question[::-1]
    ]
    return random.choice(patterns)

def run_tests():
    output = "\n--- Stress Test Results ---\n"

    sample_questions = []
    for c in chunks:
        if "Q:" in c:
            q = c.split("Q:")[1].split("A:")[0].strip()
            sample_questions.append(q)

    for i in range(5):
        original = random.choice(sample_questions)
        tricky = generate_tricky_question(original)
        worst = generate_worst_case(original)

        output += f"\nTest {i+1}\n"
        output += f"Original: {original}\n"
        output += f"Tricky: {tricky}\n"
        output += f"Worst: {worst}\n"

        output += "Result:\n"
        results = search(tricky)
        for r in results:
            output += "- " + r + "\n"

    return output

# ------------------------
# GUI APPLICATION
# ------------------------
class ChatApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Healthcare Chatbot")
        self.setGeometry(200, 200, 600, 500)

        layout = QVBoxLayout()

        self.label = QLabel("⚠️ Not medical advice. Consult a doctor.")
        layout.addWidget(self.label)

        self.chat_area = QTextEdit()
        self.chat_area.setReadOnly(True)
        layout.addWidget(self.chat_area)

        self.input_box = QLineEdit()
        layout.addWidget(self.input_box)

        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.send_message)
        layout.addWidget(self.send_button)

        self.test_button = QPushButton("Run Stress Test")
        self.test_button.clicked.connect(self.run_test_agent)
        layout.addWidget(self.test_button)

        self.setLayout(layout)

    def send_message(self):
        query = self.input_box.text()
        if not query:
            return

        self.chat_area.append(f"You: {query}")

        results = search(query)
        answer = generate_answer(results)

        self.chat_area.append(f"Bot: {answer}\n")
        self.input_box.clear()

    def run_test_agent(self):
        result = run_tests()
        self.chat_area.append(result + "\n")

# ------------------------
# RUN APP
# ------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ChatApp()
    window.show()
    sys.exit(app.exec())
# Load both indexes
main_index = faiss.read_index("main_index.bin")
extra_index = faiss.read_index("extra_index.bin")

with open("main_index.pkl", "rb") as f:
    main_chunks = pickle.load(f)

with open("extra_index.pkl", "rb") as f:
    extra_chunks = pickle.load(f)

def search_both(query):
    query_embedding = model.encode([query]).astype('float32')

    d1, i1 = main_index.search(query_embedding, 1)
    d2, i2 = extra_index.search(query_embedding, 1)

    return {
        "main": main_chunks[i1[0][0]],
        "extra": extra_chunks[i2[0][0]],
        "main_score": d1[0][0],
        "extra_score": d2[0][0]
    }
