import hashlib
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import read_pdf
from split import split_text

load_dotenv()

STORE_PATH = "vector_store.json"
HASH_PATH = ".vector_store.sha256"


def _chunks_hash(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def build_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    texts = [chunk.page_content for chunk in chunks]
    digest = _chunks_hash(texts)

    if os.path.exists(STORE_PATH) and os.path.exists(HASH_PATH):
        with open(HASH_PATH, "r", encoding="utf-8") as f:
            if f.read().strip() == digest:
                return InMemoryVectorStore.load(STORE_PATH, embeddings)

    vector_store = InMemoryVectorStore.from_texts(
        texts=texts,
        embedding=embeddings,
    )
    vector_store.dump(STORE_PATH)
    with open(HASH_PATH, "w", encoding="utf-8") as f:
        f.write(digest)
    return vector_store


if __name__ == "__main__":
    chunks = split_text(read_pdf("data/sample.pdf"))
    store = build_vector_store(chunks)
    print(store)