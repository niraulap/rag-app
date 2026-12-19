from langchain_huggingface import HuggingFaceEmbeddings

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedder():
    """Load the embedding model (downloads it once, about 90 MB, then reuses it)."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},   # every vector gets length 1
    )


if __name__ == "__main__":
    import numpy as np

    embedder = get_embedder()

    sentences = [
        "Decision trees choose splits by minimizing Gini impurity.",
        "Random forests average many trees to reduce variance.",
        "Boil the pasta for ten minutes in salted water.",
    ]
    question = "How does a tree decide where to split?"

    sentence_vectors = np.array(embedder.embed_documents(sentences))   # one vector per sentence
    question_vector = np.array(embedder.embed_query(question))         # one vector for the question

    print(f"Each vector has {len(question_vector)} numbers")
    print(f"First 5 numbers of the question vector: {np.round(question_vector[:5], 3)}\n")

    similarities = sentence_vectors @ question_vector    # vectors are length 1, so dot product = cosine similarity
    print(f"Question: {question}")
    for sentence, score in sorted(zip(sentences, similarities), key=lambda pair: -pair[1]):
        print(f"  {score:.3f}  {sentence}")