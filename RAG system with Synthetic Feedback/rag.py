from sentence_transformers import SentenceTransformer
from transformers import pipeline
import numpy as np
import os
import pickle


# ------------------ TEXT CHUNKING ------------------

def chunk_text(text, chunk_size=400, chunk_overlap=50):

    text = text.replace("\n", " ").strip()

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start += chunk_size - chunk_overlap

    return chunks


# ------------------ RETRIEVAL ------------------

def get_top_docs(query, docs, embeddings, model, top_k=5):

    # Safety check
    if len(docs) == 0:
        return [], []

    if len(embeddings) != len(docs):

        print("\nEmbeddings mismatch detected.")
        print("Deleting old embeddings and recreating...\n")

        if os.path.exists("embeddings.pkl"):
            os.remove("embeddings.pkl")

        embeddings = model.encode(
            docs,
            batch_size=32,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        with open("embeddings.pkl", "wb") as f:
            pickle.dump(embeddings, f)

    query_emb = model.encode(
        [query],
        convert_to_numpy=True,
        show_progress_bar=False
    )[0]

    # normalize query embedding
    query_emb = query_emb / (
        np.linalg.norm(query_emb) + 1e-10
    )

    # normalize document embeddings
    doc_embs = embeddings / (
        np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    )

    # cosine similarity
    scores = np.dot(doc_embs, query_emb)

    # safer indexing
    top_indices = np.argsort(scores)[::-1]

    valid_indices = []

    for i in top_indices:

        if i < len(docs):
            valid_indices.append(i)

        if len(valid_indices) == top_k:
            break

    retrieved_docs = [docs[i] for i in valid_indices]

    retrieved_scores = scores[valid_indices]

    return retrieved_docs, retrieved_scores


# ------------------ SIMPLE CRITIC ------------------

def simple_critic(context, answer):

    context = context.lower()
    answer = answer.lower()

    if answer in context:
        return "CORRECT"

    context_words = set(context.split())
    answer_words = set(answer.split())

    overlap = len(context_words.intersection(answer_words))

    if overlap >= 2:
        return "CORRECT"

    return "WRONG"


# ------------------ LOAD DATA ------------------

with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

docs = chunk_text(text)

print(f"\nTotal Chunks Created: {len(docs)}")


# ------------------ LOAD EMBEDDING MODEL ------------------

print("\nLoading embedding model...")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")


# ------------------ SAVE / LOAD EMBEDDINGS ------------------

embedding_file = "embeddings.pkl"

recreate_embeddings = False

if os.path.exists(embedding_file):

    print("\nLoading saved embeddings...")

    with open(embedding_file, "rb") as f:
        embeddings = pickle.load(f)

    # Fix mismatch issue
    if len(embeddings) != len(docs):

        print("\nEmbedding mismatch found.")
        print("Recreating embeddings...\n")

        recreate_embeddings = True

else:
    recreate_embeddings = True


if recreate_embeddings:

    print("\nCreating embeddings...")

    embeddings = embed_model.encode(
        docs,
        batch_size=32,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    with open(embedding_file, "wb") as f:
        pickle.dump(embeddings, f)

    print("\nEmbeddings saved!")


# ------------------ GENERATION MODEL ------------------

print("\nLoading generation model...")

generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)


# ------------------ CHAT MEMORY ------------------

chat_history = []


# ------------------ MAIN LOOP ------------------

while True:

    query = input("\nAsk something (type 'exit' to stop): ")

    if query.lower() == "exit":
        break


    # ------------------ MEMORY CONTEXT ------------------

    memory_context = ""

    for item in chat_history[-5:]:

        memory_context += f"""
Previous Question: {item['question']}
Previous Answer: {item['answer']}
"""


    # ------------------ SMART PRONOUN RESOLUTION ------------------

    last_answer = ""

    if len(chat_history) > 0:
        last_answer = chat_history[-1]["answer"]

    query_lower = query.lower()

    if " it " in f" {query_lower} ":
        query = query.replace("it", last_answer)

    if " he " in f" {query_lower} ":
        query = query.replace("he", last_answer)

    if " she " in f" {query_lower} ":
        query = query.replace("she", last_answer)

    if " they " in f" {query_lower} ":
        query = query.replace("they", last_answer)


    # ------------------ QUERY REWRITE ------------------

    rewrite_prompt = f"""
Rewrite the question into a clear standalone search query.

Question:
{query}

Standalone Query:
"""

    rewritten = generator(
        rewrite_prompt,
        max_new_tokens=50
    )[0]["generated_text"].strip()

    print("\nRewritten Query:\n", rewritten)


    # ------------------ RETRIEVE DOCUMENTS ------------------

    relevant_docs, scores = get_top_docs(
        rewritten,
        docs,
        embeddings,
        embed_model
    )

    # Safety
    if len(scores) == 0:

        print("\nFinal Answer:\n I don't know")

        continue

    confidence = float(scores[0])

    print("\nTop Scores:", scores)

    print("\nRetrieval Confidence:", round(confidence, 3))

    print("\nRetrieved Docs:\n")

    for i, doc in enumerate(relevant_docs, start=1):
        print(f"[{i}] {doc}\n")


    # ------------------ LOW CONFIDENCE CHECK ------------------

    if confidence < 0.15:

        final_answer = "I don't know (low retrieval confidence)"

        print("\nFinal Answer:\n", final_answer)

        continue


    # ------------------ CONTEXT ------------------

    context = " ".join(relevant_docs)


    # ------------------ FINAL PROMPT ------------------

    prompt = f"""
You are a precise AI assistant.

Rules:
- Answer ONLY using the provided context
- Do NOT hallucinate
- Keep answers short and factual
- If answer is unavailable say:
  I don't know

Conversation History:
{memory_context}

Retrieved Context:
{context}

Question:
{rewritten}

Answer:
"""


    # ------------------ GENERATE ANSWER ------------------

    response = generator(
        prompt,
        max_new_tokens=50
    )

    initial_answer = response[0]["generated_text"].strip()

    print("\nInitial Answer:\n", initial_answer)


    # ------------------ CRITIC ------------------

    critic_output = simple_critic(
        context,
        initial_answer
    )

    print("\nCritic:\n", critic_output)


    # ------------------ IMPROVEMENT STEP ------------------

    if critic_output == "WRONG":

        improve_prompt = f"""
Answer correctly using ONLY the context.

Context:
{context}

Question:
{rewritten}

Correct Answer:
"""

        improved = generator(
            improve_prompt,
            max_new_tokens=50
        )

        final_answer = improved[0]["generated_text"].strip()

        if final_answer == "":
            final_answer = "I don't know"

    else:

        final_answer = initial_answer


    # ------------------ FINAL OUTPUT ------------------

    print("\nFinal Answer:\n", final_answer)


    # ------------------ SAVE MEMORY ------------------

    chat_history.append({
        "question": query,
        "answer": final_answer
    })


    # ------------------ DISPLAY MEMORY ------------------

    print("\nChat Memory:\n")

    for i, item in enumerate(chat_history, start=1):

        print(f"{i}. Q: {item['question']}")
        print(f"   A: {item['answer']}\n")