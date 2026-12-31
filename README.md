# 📌 Career Digital Twin

> Conversational AI agent that represents a researcher professionally on their website, answering career questions grounded in their actual documents.

## 📖 Overview
 - Implements a full RAG pipeline that ingests personal career documents — CV, LinkedIn profile, research papers, project descriptions, and blog posts — and serves them through an agentic chatbot on a personal website.
 - Built on OpenAI `gpt-6-luna` for generation and `text-embedding-3-small` for embeddings, with ChromaDB as an ephemeral in-memory vector store for cosine similarity search.
 - Deployed on HuggingFace Spaces via Gradio 5, providing a public URL without requiring any infrastructure management.
 - Extends a basic RAG chatbot with an agentic tool-use loop: two callable tools enable the agent to capture visitor contact details and log unanswered questions, both surfaced as real-time Pushover push notifications.

## 🏢 Business Impact
Researchers and engineers repeatedly field identical career questions from recruiters, collaborators, and conference attendees — a static CV cannot engage or adapt to follow-up questions. This system replaces that friction with a 24/7 AI agent that speaks in the owner's voice and answers only from verified document sources, eliminating hallucinated credentials. Beyond passive answering, the agent actively captures interested visitors' contact details and flags knowledge gaps as push notifications, converting a portfolio page into a lightweight lead-generation and content-improvement tool.

## 🚀 Features
✅ **Factually Grounded RAG:** Responses are synthesized from retrieved document chunks, not model memory — every claim traces back to a source file in the `me/` folder.  
✅ **Agentic Tool Use:** Runs a full agentic loop with two function-calling tools: one records visitor email leads, the other logs questions the agent could not answer.  
✅ **Real-Time Push Notifications:** Pushover alerts are dispatched instantly when a visitor shares contact info or asks a question outside the indexed knowledge base.  
✅ **Multi-Turn Conversation:** Full conversation history is injected into every API call, enabling coherent multi-step follow-up questions within a session.  
✅ **Flexible Document Ingestion:** The `me/` folder accepts PDFs, plain text, and Markdown; the ingestion pipeline applies sentence-aware chunking (500-char chunks, 100-char overlap) and batch-embeds all content at startup.  
✅ **One-Command Deployment:** Ships to HuggingFace Spaces with `gradio deploy`; API keys and notification credentials are managed via Space Secrets.  

## ⚙️ Tech Stack
| Technology             | Purpose                                                                          |
| ---------------------- | -------------------------------------------------------------------------------- |
| `Python 3.10+`         | Core runtime language                                                            |
| `OpenAI SDK`           | GPT-6 Luna for chat completions; text-embedding-3-small for document and query embeddings |
| `ChromaDB`             | Ephemeral in-memory vector store with cosine similarity search over chunked documents |
| `Gradio 5`             | Chat UI framework and HuggingFace Spaces deployment CLI                          |
| `pypdf`                | Extracts text from PDF files (CV, LinkedIn export, research papers) during ingestion |
| `python-dotenv`        | Loads OPENAI_API_KEY and Pushover credentials from the local `.env` file         |
| `requests`             | Sends HTTP POST calls to the Pushover notification REST API                      |
| `numpy`                | Numerical array operations underpinning the embedding and retrieval pipeline     |
| `HuggingFace Spaces`   | Cloud hosting platform providing a persistent public URL for the Gradio app      |

## 📂 Project Structure
<pre>
📦 Career_Digital_Twin
 ┣ 📜 app.py
 ┣ 📜 ingest.py
 ┣ 📜 requirements.txt
 ┣ 📂 me
 ┃ ┣ 📂 blog
 ┃ ┣ 📂 papers
 ┃ ┗ 📂 projects
 ┣ 📜 LICENSE
 ┗ 📜 README.md
</pre>

> **Why an ephemeral vector store?** ChromaDB is initialized as an `EphemeralClient` — nothing is written to disk. The store is rebuilt from the `me/` folder on every launch (10–30 seconds), keeping the index automatically in sync with the latest documents without migration steps or stale data.

> **Why `summary.txt` is special:** Unlike other documents in `me/`, `summary.txt` is injected verbatim into every system prompt as a persona anchor — not only when semantically retrieved — guaranteeing the agent always has a grounded identity statement regardless of the query topic.

## 🛠️ Installation

1️⃣ **Clone the repository**
<pre>
git clone https://github.com/real-ahmed-moussa/career-digital-twin.git
cd career-digital-twin
</pre>

2️⃣ **Create a virtual environment and install dependencies**
<pre>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
</pre>

3️⃣ **Configure environment variables**
<pre>
cp .env.example .env
# Edit .env — set OPENAI_API_KEY (required)
# Set PUSHOVER_TOKEN and PUSHOVER_USER to enable push notifications (optional)
</pre>

4️⃣ **Add your personal documents to `me/`**
<pre>
me/
├── cv.pdf           # Your CV
├── linkedin.pdf     # LinkedIn profile export
├── summary.txt      # 2–4 sentence identity anchor (required by app.py)
├── papers/          # Research papers (PDF or .txt)
├── projects/        # Project descriptions (.txt or .md)
└── blog/            # Blog posts (.txt or .md)
</pre>

5️⃣ **Run the app locally**
<pre>
python app.py
</pre>

The app builds the vector store on first launch (10–30 seconds), then opens at http://localhost:7860.

6️⃣ **Deploy to HuggingFace Spaces** *(optional)*
<pre>
pip install "gradio[oauth]"
gradio deploy
</pre>

In your Space settings → *Secrets*, add `OPENAI_API_KEY` (required), and optionally `PUSHOVER_TOKEN` and `PUSHOVER_USER`.

## 📊 Results
 - **Task:** Conversational RAG agent for personal career representation, answering natural-language queries about research, publications, skills, and professional background.
 - **Retrieval:** Top-5 cosine similarity search over ChromaDB returns relevant document chunks per query, sourced across CV, LinkedIn profile, research papers, and project files.
 - **Agentic capability:** The agent reliably calls `record_user_details` when visitors provide contact information and `record_unknown_question` for out-of-scope queries, with both events delivered as real-time Pushover notifications.
 - **Deployment:** Live on HuggingFace Spaces with a public URL, operational 24/7 without manual intervention or infrastructure overhead.

## 📝 License
This project is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use needs my permission.
