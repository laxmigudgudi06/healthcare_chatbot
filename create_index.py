import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

def load_data(file):
    with open(file, 'r', encoding='utf-8') as f:
        text = f.read()
    return [c for c in text.split('\n') if c.strip()]

def create_index(chunks, name):
    embeddings = model.encode(chunks)
    embeddings = np.array(embeddings).astype('float32')

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, f"{name}.bin")

    with open(f"{name}.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print(f"✅ {name} index created")

if __name__ == "__main__":
    main_chunks = load_data("healthcare_data.txt")
    extra_chunks = load_data("extra_healthcare_data.txt")

    create_index(main_chunks, "main_index")
    create_index(extra_chunks, "extra_index")

