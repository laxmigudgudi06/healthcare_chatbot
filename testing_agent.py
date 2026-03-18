import faiss
import pickle
import numpy as np
import random
import nltk
from sentence_transformers import SentenceTransformer
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load index + data
index = faiss.read_index("faiss_index.bin")

with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# ---------------------------
# SEARCH FUNCTION
# ---------------------------
def search(query, k=2):
    query_embedding = model.encode([query]).astype('float32')
    distances, indices = index.search(query_embedding, k)
    return [chunks[i] for i in indices[0]]

# ---------------------------
# SYNONYM GENERATOR
# ---------------------------
def get_synonyms(word):
    synonyms = []
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonyms.append(lemma.name())
    return list(set(synonyms))

# ---------------------------
# TRICK QUESTION GENERATOR
# ---------------------------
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

# ---------------------------
# WORST CASE GENERATOR
# ---------------------------
def generate_worst_case(question):
    patterns = [
        question.lower(),
        question.upper(),
        question.replace(" ", ""),
        "??? " + question,
        question + " please explain in detail",
        "I am confused, " + question,
        "Can you tell me " + question + " quickly??",
        question[::-1]  # reverse string (extreme case)
    ]
    return random.choice(patterns)

# ---------------------------
# MAIN TEST LOOP
# ---------------------------
def run_tests(num_tests=10):
    print("\n🚀 Running Stress Tests on Vector DB...\n")

    sample_questions = []

    # extract questions from chunks
    for c in chunks:
        if "Q:" in c:
            q = c.split("Q:")[1].split("A:")[0].strip()
            sample_questions.append(q)

    for i in range(num_tests):
        original = random.choice(sample_questions)

        tricky = generate_tricky_question(original)
        worst = generate_worst_case(original)

        print(f"\n🔹 Test Case {i+1}")
        print("Original:", original)
        print("Tricky :", tricky)
        print("Worst  :", worst)

        # Test retrieval
        print("\nTop Result (Tricky):")
        for r in search(tricky):
            print("-", r)

        print("\nTop Result (Worst):")
        for r in search(worst):
            print("-", r)

        print("\n" + "-"*50)

# ---------------------------
# RUN
# ---------------------------
if __name__ == "__main__":
    run_tests(10)
