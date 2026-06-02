from flask import Flask, render_template_string, request
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import numpy as np
import os
import pickle

app = Flask(__name__)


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

    if len(docs) == 0:
        return [], []

    query_emb = model.encode(
        [query],
        convert_to_numpy=True,
        show_progress_bar=False
    )[0]

    query_emb = query_emb / (
        np.linalg.norm(query_emb) + 1e-10
    )

    doc_embs = embeddings / (
        np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    )

    scores = np.dot(doc_embs, query_emb)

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

    if len(embeddings) != len(docs):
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


# ------------------ HTML PAGE ------------------

HTML = """

<!DOCTYPE html>
<html>

<head>

<title>Advanced RAG Assistant</title>

<style>

body{
    margin:0;
    padding:0;
    background:#0f172a;
    font-family:Arial;
    color:white;
}

.container{
    width:90%;
    max-width:1200px;
    margin:auto;
    margin-top:30px;
}

.title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#38bdf8;
}

.subtitle{
    text-align:center;
    margin-top:10px;
    color:#cbd5e1;
    margin-bottom:30px;
}

.chat-box{
    background:#1e293b;
    padding:30px;
    border-radius:20px;
    box-shadow:0px 0px 25px rgba(0,0,0,0.5);
}

textarea{
    width:100%;
    height:100px;
    border:none;
    border-radius:15px;
    background:#334155;
    color:white;
    padding:15px;
    font-size:16px;
    outline:none;
}

button{
    margin-top:20px;
    width:100%;
    padding:15px;
    border:none;
    border-radius:15px;
    background:#0ea5e9;
    color:white;
    font-size:18px;
    cursor:pointer;
    font-weight:bold;
}

button:hover{
    background:#0284c7;
}

.section{
    margin-top:25px;
    background:#111827;
    padding:20px;
    border-radius:15px;
}

.section-title{
    font-size:24px;
    color:#38bdf8;
    margin-bottom:15px;
    font-weight:bold;
}

.answer{
    font-size:18px;
    line-height:1.8;
}

.doc{
    background:#1e293b;
    margin-top:10px;
    padding:15px;
    border-radius:10px;
    color:#cbd5e1;
}

.score{
    color:#22c55e;
    font-weight:bold;
}

</style>

</head>

<body>

<div class="container">

<div class="title">
🤖 Advanced RAG Assistant
</div>

<div class="subtitle">
AI Powered Retrieval Augmented Generation System
</div>

<div class="chat-box">

<form method="POST">

<textarea
name="query"
placeholder="Ask anything..."
></textarea>

<button type="submit">
Ask AI
</button>

</form>

</div>

{% if query %}

<div class="section">

<div class="section-title">
👨 Your Question
</div>

<div class="answer">
{{query}}
</div>

</div>

<div class="section">

<div class="section-title">
🤖 AI Answer
</div>

<div class="answer">
{{answer}}
</div>

</div>

<div class="section">

<div class="section-title">
📊 Retrieval Confidence
</div>

<div class="answer score">
{{confidence}}
</div>

</div>

<div class="section">

<div class="section-title">
📚 Retrieved Documents
</div>

{% for doc in docs %}

<div class="doc">
{{doc}}
</div>

{% endfor %}

</div>

{% endif %}

</div>

</body>
</html>

"""


# ------------------ MAIN ROUTE ------------------

@app.route("/", methods=["GET", "POST"])

def home():

    final_answer = ""
    confidence = ""
    retrieved_docs = []
    query = ""

    if request.method == "POST":

        query = request.form["query"]

        memory_context = ""

        for item in chat_history[-5:]:

            memory_context += f"""
Previous Question: {item['question']}
Previous Answer: {item['answer']}
"""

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

        # ------------------ RETRIEVAL ------------------

        relevant_docs, scores = get_top_docs(
            rewritten,
            docs,
            embeddings,
            embed_model
        )

        if len(scores) == 0:

            final_answer = "I don't know"

            return render_template_string(
                HTML,
                query=query,
                answer=final_answer,
                confidence="0",
                docs=[]
            )

        confidence = round(float(scores[0]), 3)

        retrieved_docs = relevant_docs

        context = " ".join(retrieved_docs)

        # ------------------ FINAL PROMPT ------------------

        prompt = f"""
You are a precise AI assistant.

Rules:
- Answer ONLY using provided context
- Do NOT hallucinate
- Keep answers short and factual
- If answer not found say:
  I don't know

Conversation History:
{memory_context}

Retrieved Context:
{context}

Question:
{rewritten}

Answer:
"""

        response = generator(
            prompt,
            max_new_tokens=50
        )

        initial_answer = response[0]["generated_text"].strip()

        critic_output = simple_critic(
            context,
            initial_answer
        )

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

        chat_history.append({
            "question": query,
            "answer": final_answer
        })

    return render_template_string(
        HTML,
        query=query,
        answer=final_answer,
        confidence=confidence,
        docs=retrieved_docs
    )


# ------------------ RUN APP ------------------

if __name__ == "__main__":

    app.run(debug=True)