from load import read_pdf
from embedding import build_vector_store
from split import split_text

def ask(store,question,l=3):
    result = store.similarity_search(question,k=l)
    context = ""
    for document in result:
        context += document.page_content
    return context


if __name__ == "__main__":
    store = build_vector_store(split_text(read_pdf("data/sample.pdf")))  
    question = input("Ask a question: ")
    print(ask(store,question))      