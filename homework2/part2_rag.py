"""
Part 2: RAG pipeline over Wikipedia pages for 10 movies, using LangChain
with explicit components (loader, splitter, embeddings, vector store,
retriever, prompt template, LLM) rather than a single pre-built chain.
"""
import json
import os
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datetime as _dt
import wikipedia
wikipedia.API_URL = "https://en.wikipedia.org/w/api.php"
wikipedia.set_rate_limiting(True, min_wait=_dt.timedelta(milliseconds=800))

from dotenv import load_dotenv
from langchain_community.document_loaders import WikipediaLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv("homework2/.env")

MOVIES = [
    "The Matrix",
    "Inception",
    "The Godfather",
    "Pulp Fiction",
    "Titanic (1997 film)",
    "The Dark Knight",
    "Forrest Gump",
    "Interstellar (film)",
    "The Shawshank Redemption",
    "Parasite (2019 film)",
]

QUESTIONS = [
    "Who directed Inception and in what year was it released?",
    "What is the name of the fictional prison in The Shawshank Redemption?",
    "Which actor played the Joker in The Dark Knight?",
    "What ocean liner sinks in the movie Titanic, and in what year did the real ship sink?",
    "What awards did Parasite win at the Academy Awards?",
]

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "Answer the question using ONLY the context below. "
        "If the answer is not contained in the context, say you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    ),
)


def load_documents():
    # Wikipedia's API occasionally returns an empty/invalid response for no clear reason
    # (unrelated to the page existing), so each page gets a few retries with a growing
    # wait time before we give up on it.
    docs = []
    for title in MOVIES:
        print(f"Loading Wikipedia page: {title}")
        loaded = None
        for attempt in range(6):
            try:
                loaded = WikipediaLoader(query=title, load_max_docs=1).load()
                if loaded:
                    break
            except Exception as e:
                pass
            wait = 3 * (attempt + 1)
            print(f"  attempt {attempt+1} failed; retrying in {wait}s")
            time.sleep(wait)
        if not loaded:
            print(f"  WARNING: no page found for {title} after retries")
            continue
        for d in loaded:
            d.metadata["movie_query"] = title
        docs.extend(loaded)
        time.sleep(1.0)
    return docs


def build_vectorstore(docs, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    print(f"Split {len(docs)} documents into {len(chunks)} chunks "
          f"(chunk_size={chunk_size}, overlap={chunk_overlap})")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, chunks


def format_context(retrieved_docs):
    parts = []
    for i, d in enumerate(retrieved_docs):
        src = d.metadata.get("title", d.metadata.get("movie_query", "unknown"))
        parts.append(f"[Chunk {i+1} | source: {src}]\n{d.page_content}")
    return "\n\n".join(parts)


def run_query(question, retriever, llm, k=3):
    # This is the RAG pipeline, wired by hand instead of a single pre-built LangChain "chain":
    # 1. retriever.invoke() -- find the top-k most relevant chunks for the question.
    # 2. format_context() + PROMPT.format() -- stuff those chunks into the prompt template.
    # 3. llm.invoke() -- send the filled-in prompt to the LLM and get an answer back.
    retrieved_docs = retriever.invoke(question)[:k]
    context = format_context(retrieved_docs)
    prompt_str = PROMPT.format(context=context, question=question)
    answer = None
    if llm is not None:
        response = llm.invoke(prompt_str)
        answer = response.content
    return {
        "question": question,
        "retrieved": [
            {
                "source": d.metadata.get("title", d.metadata.get("movie_query")),
                "text": d.page_content,
            }
            for d in retrieved_docs
        ],
        "answer": answer,
    }


def main():
    print("=== Loading documents ===")
    docs = load_documents()
    with open("homework2/data/raw_docs_meta.json", "w") as f:
        json.dump(
            [{"title": d.metadata.get("title"), "len": len(d.page_content)} for d in docs],
            f,
            indent=2,
        )

    print("\n=== Building default vector store (chunk_size=500, overlap=50) ===")
    vectorstore, chunks = build_vectorstore(docs, 500, 50)
    vectorstore.save_local("homework2/.faiss_index/default")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Groq's API speaks the same request/response format as OpenAI's, so LangChain's
    # ChatOpenAI class works with it directly -- just point base_url at Groq's endpoint
    # and pass a Groq API key and one of Groq's hosted model names instead of OpenAI's.
    api_key = os.getenv("GROQ_API_KEY")
    llm = None
    if api_key:
        model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        llm = ChatOpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            model=model_name,
            temperature=0,
        )
        print(f"LLM configured: Groq {model_name}")
    else:
        print("No GROQ_API_KEY found in homework2/.env -- skipping LLM calls, "
              "retrieval-only dry run.")

    results = []
    for q in QUESTIONS:
        print(f"\n--- Question: {q} ---")
        r = run_query(q, retriever, llm)
        for i, chunk in enumerate(r["retrieved"]):
            print(f"  [{i+1}] ({chunk['source']}) {chunk['text'][:150]}...")
        if r["answer"] is not None:
            print(f"  ANSWER: {r['answer']}")
        results.append(r)

    with open("homework2/data/part2_default_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Re-run 2 of the 5 questions with a different chunk configuration.
    print("\n=== Building alt vector store (chunk_size=300, overlap=20) ===")
    alt_vectorstore, alt_chunks = build_vectorstore(docs, 300, 20)
    alt_vectorstore.save_local("homework2/.faiss_index/alt")
    alt_retriever = alt_vectorstore.as_retriever(search_kwargs={"k": 3})

    alt_questions = QUESTIONS[:2]
    alt_results = []
    for q in alt_questions:
        print(f"\n--- [ALT CONFIG] Question: {q} ---")
        r = run_query(q, alt_retriever, llm)
        for i, chunk in enumerate(r["retrieved"]):
            print(f"  [{i+1}] ({chunk['source']}) {chunk['text'][:150]}...")
        if r["answer"] is not None:
            print(f"  ANSWER: {r['answer']}")
        alt_results.append(r)

    with open("homework2/data/part2_alt_results.json", "w") as f:
        json.dump(alt_results, f, indent=2)

    print("\nDone. Results saved to homework2/data/part2_*.json")


if __name__ == "__main__":
    main()
