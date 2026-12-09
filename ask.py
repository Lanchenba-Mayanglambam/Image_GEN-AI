from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from load import read_pdf
from split import split_text
from embedding import build_vector_store
from retrieve import ask as retrieve_context

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


def ask(question, context):
    prompt = f"Answer from the context.\nContext: {context}\nQuestion: {question}"
    answer = llm.invoke(prompt)
    return answer.text


if __name__ == "__main__":
    text = read_pdf("data/sample.pdf")
    texts = split_text(text)
    store = build_vector_store(texts)
    print("Chat with your pdf : type 'exit' to quit.")
    while True:
        question = input("Question : ")
        if question.lower().strip() == "exit":
            break
        print(ask(question, retrieve_context(store, question)))