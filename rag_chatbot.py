import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load FAISS index
index = faiss.read_index("faiss_index.bin")

# Load chunks
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# Search function
def search(query, k=3):
    query_embedding = model.encode([query]).astype('float32')

    distances, indices = index.search(query_embedding, k)

    results = []
    for i in indices[0]:
        results.append(chunks[i])

    return results


# Chatbot
def chatbot():
    print("Healthcare Chatbot (type 'exit' to quit)\n")

    while True:
        query = input("\nYou: ")

        if query.lower() == "exit":
            break

        results = search(query)

        print("\nBot:")
        for r in results:
            print("-", r)

# Run
if __name__ == "__main__":
    chatbot()

