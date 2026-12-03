from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf
from split import split_text    

load_dotenv()


def buil_vector_store(chunks):
    embedding = GoogleGenerativeAIEmbeddings(model_name="gemini-1.5-flash-latest")
    vector_store = InMemoryVectorStore.from_texts(texts = [chunk.page_content for chunk in chunks], embedding=embeddings)
    return vector_store


if __name__ == "__main__":
    chunks = split_text(load_pdf("data/sample.pdf"))    
    store = build_vector_store(chunks)
    print(store)      