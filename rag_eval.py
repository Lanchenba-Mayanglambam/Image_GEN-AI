from load import read_pdf
from split import split_text
from embedding import build_vector_store
from retrieve import retrieve
from ask import ask
import time     


pdf_path = "data/sample.pdf"
GOLDEN_SET = [
    (
        "How long do migraine headache attacks typically last?",
        "4 to 72 hours",
        "headache attacks lasting 4 to 72 hours.",
    ),
    (
        "What blood pressure reading typically defines hypertension?",
        "≥ 130/80 mmHg",
        "Persistently elevated arterial blood pressure (typically ≥ 130/80 mmHg)",
    ),
    (
        "How long does a common cold typically take to resolve?",
        "7 to 10 days",
        "typically resolve within 7 to 10 days.",
    ),
]

def main():
    chunks = split_text(read_pdf(pdf_path))
    store = build_vector_store(chunks)

    hits, rrs, grounded, correctness, times = [], [], [], [], []

    for i, (question, ref_answer, ref_chunk) in enumerate(GOLDEN_SET, 1):
        start = time.time()
        retrieved_chunks = retrieve(question, store)
        context = "\n\n".join(c.page_content for c in retrieved_chunks)
        answer = ask(question, context)
        times.append(time.time() - start)

        rank = next(
            (idx for idx, c in enumerate(retrieved_chunks, 1) if ref_chunk.lower() in c.page_content.lower()),
            None,
        )
        hits.append(1 if rank else 0)
        rrs.append(1 / rank if rank else 0)
        grounded.append(1 if ref_chunk.lower() in context.lower() else 0)
        correctness.append(1 if ref_answer.lower() in answer.lower() else 0)

        print(f"\nQ{i}: {question}")
        print(f"Answer     : {answer}")
        print(f"Hit={hits[-1]} | RR={rrs[-1]:.2f} | Grounded={grounded[-1]} | Correct={correctness[-1]} | Time={times[-1]:.2f}s")

    n = len(GOLDEN_SET)
    print("\n=== Evaluation Summary ===")
    print(f"Hit Rate    : {sum(hits) / n:.0%}")
    print(f"MRR         : {sum(rrs) / n:.2f}")
    print(f"Groundedness: {sum(grounded) / n:.0%}")
    print(f"Correctness : {sum(correctness) / n:.0%}")
    print(f"Avg Time    : {sum(times) / n:.2f}s")


if __name__ == "__main__":
    main()