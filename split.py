from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import read_pdf


def split_text(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )

    return text_splitter.create_documents([text])


if __name__ == "__main__":
    text = read_pdf("data/sample.pdf")

    chunks = split_text(text)

    print("Total chunks:", len(chunks))
    print(chunks[0].page_content)