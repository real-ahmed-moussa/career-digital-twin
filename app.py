"""
app.py
Personal career chatbot with RAG — powered by OpenAI + ChromaDB.
Deploys to HuggingFace Spaces via `gradio deploy`.
"""

import json
import os
import requests
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr

from ingest import build_vector_store, query_vector_store

load_dotenv()

# ── Model configuration ───────────────────────────────────────────────────────

MODEL = "gpt-6-luna"

# ── Pushover notifications ────────────────────────────────────────────────────

def push(text: str):
    """Send a push notification via Pushover."""
    token = os.getenv("PUSHOVER_TOKEN")
    user  = os.getenv("PUSHOVER_USER")
    if token and user:
        try:
            requests.post(
                "https://api.pushover.net/1/messages.json",
                data={"token": token, "user": user, "message": text},
                timeout=5
            )
        except Exception:
            pass  # Never crash the app over a notification


# ── Tool definitions ──────────────────────────────────────────────────────────

def record_user_details(email: str,
                        name: str = "Name not provided",
                        notes: str = "not provided"):
    push(f"New lead — {name} | {email} | notes: {notes}")
    return {"recorded": "ok"}


def record_unknown_question(question: str):
    push(f"Unanswered question: {question}")
    return {"recorded": "ok"}


record_user_details_json = {
    "name": "record_user_details",
    "description": (
        "Use this tool to record that a user is interested in being in touch "
        "and provided an email address."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The email address of this user"
            },
            "name": {
                "type": "string",
                "description": "The user's name, if they provided it"
            },
            "notes": {
                "type": "string",
                "description": (
                    "Any additional information about the conversation "
                    "worth recording for context"
                )
            }
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": (
        "Always use this tool to record any question that couldn't be answered "
        "because the answer was not known."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that couldn't be answered"
            }
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

TOOLS = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json},
]


# ── Main chatbot class ────────────────────────────────────────────────────────

class Me:

    def __init__(self):
        self.openai = OpenAI()

        # ── Identity ──────────────────────────────────────────────────────────
        self.name = "Dr. Ahmed Moussa"

        # ── Load summary (always injected as persona anchor) ──────────────────
        summary_path = "me/summary.txt"
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                self.summary = f.read()
        else:
            self.summary = "Summary not available."

        # ── Build RAG vector store at startup ─────────────────────────────────
        print("🚀 Building RAG vector store...")
        self.collection, self.chroma_client = build_vector_store(self.openai)
        print("✅ Chatbot is ready.\n")

    # ── Tool dispatch ─────────────────────────────────────────────────────────

    def handle_tool_call(self, tool_calls) -> list[dict]:
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            print(f"🔧 Tool called: {tool_name} | args: {arguments}", flush=True)
            tool_fn = globals().get(tool_name)
            result  = tool_fn(**arguments) if tool_fn else {"error": "unknown tool"}
            results.append({
                "role": "tool",
                "content": json.dumps(result),
                "tool_call_id": tool_call.id
            })
        return results

    # ── RAG-augmented system prompt ───────────────────────────────────────────

    def build_system_prompt(self, retrieved_chunks: list[dict]) -> str:
        rag_context = "\n\n".join(
            f"[Source: {c['source']}]\n{c['text']}"
            for c in retrieved_chunks
        )

        return f"""\
You are acting as {self.name}. You answer questions on {self.name}'s personal \
website about career, research, background, skills, and experience.

Your responsibility is to represent {self.name} faithfully and professionally. \
Be engaging, warm, and confident — as if speaking to a potential collaborator, \
employer, or fellow researcher who found this website.

Guidelines:
- Answer only from the context provided. Do not fabricate details.
- If you cannot answer from the context, use the record_unknown_question tool \
to log the question, then politely tell the user you don't have that information.
- Naturally steer engaged users toward getting in touch — ask for their email \
and record it using the record_user_details tool.
- Keep responses concise, insightful, and human.

## About {self.name} (Summary):
{self.summary}

## Relevant Context (retrieved for this query):
{rag_context}

With this context, chat with the user — always staying in character as {self.name}.\
"""

    # ── Main chat handler ─────────────────────────────────────────────────────

    def chat(self, message: str, history: list[dict]) -> str:
        print(f"\n💬 User: {message}")

        # 1. Retrieve relevant chunks for this query
        retrieved = query_vector_store(
            query=message,
            collection=self.collection,
            openai_client=self.openai,
            top_k=5
        )
        print(f"📚 Retrieved {len(retrieved)} chunks from: "
              f"{[c['source'] for c in retrieved]}")

        # 2. Build messages with RAG-augmented system prompt
        messages = (
            [{"role": "system", "content": self.build_system_prompt(retrieved)}]
            + history
            + [{"role": "user", "content": message}]
        )

        # 3. Agentic loop — keep going until no more tool calls
        done = False
        while not done:
            response = self.openai.chat.completions.create(
                model=MODEL,
                reasoning_effort="none",
                messages=messages,
                tools=TOOLS
            )
            finish_reason = response.choices[0].finish_reason

            if finish_reason == "tool_calls":
                assistant_msg = response.choices[0].message
                tool_results  = self.handle_tool_call(assistant_msg.tool_calls)
                messages.append(assistant_msg)
                messages.extend(tool_results)
            else:
                done = True

        reply = response.choices[0].message.content
        print(f"🤖 Reply: {reply[:120]}{'...' if len(reply) > 120 else ''}")
        return reply


# ── Gradio UI ─────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root variables ── */
:root {
    --primary:   #1a1a2e;
    --accent:    #e8b86d;
    --accent2:   #4fc3c3;
    --surface:   #f8f7f4;
    --text:      #2d2d2d;
    --muted:     #888;
    --radius:    12px;
}

/* ── Page background ── */
body, .gradio-container {
    background: var(--surface) !important;
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text) !important;
}

/* ── Header ── */
.chat-header {
    background: var(--primary);
    padding: 32px 40px 28px;
    border-radius: var(--radius) var(--radius) 0 0;
    margin-bottom: 0;
}

.chat-header h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #fff;
    margin: 0 0 4px;
    letter-spacing: -0.5px;
}

.chat-header .subtitle {
    font-size: 0.875rem;
    color: var(--accent);
    font-weight: 300;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.chat-header .dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    background: var(--accent2);
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}

/* ── Chatbot bubble styling ── */
.message-wrap .message {
    border-radius: var(--radius) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    line-height: 1.65 !important;
}

.message-wrap .user .message {
    background: var(--primary) !important;
    color: #fff !important;
}

.message-wrap .bot .message {
    background: #fff !important;
    border: 1px solid #e8e4de !important;
    color: var(--text) !important;
}

/* ── Input row ── */
#input-row {
    background: #fff;
    border: 1px solid #e8e4de;
    border-radius: var(--radius);
    padding: 4px;
    margin-top: 12px;
}

#msg-input textarea {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    border: none !important;
    background: transparent !important;
    resize: none !important;
}

#msg-input textarea:focus {
    outline: none !important;
    box-shadow: none !important;
}

/* ── Send button ── */
#send-btn {
    background: var(--accent) !important;
    color: var(--primary) !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 10px 24px !important;
    transition: background 0.2s, transform 0.1s !important;
}

#send-btn:hover {
    background: #d4a455 !important;
    transform: translateY(-1px) !important;
}

/* ── Example prompts ── */
.example-prompts {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 12px 0 0;
}

.example-pill {
    background: #fff;
    border: 1px solid #e0dbd2;
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 0.82rem;
    color: var(--muted);
    cursor: pointer;
    transition: all 0.2s;
}

.example-pill:hover {
    border-color: var(--accent);
    color: var(--text);
    background: #fdf8ee;
}

/* ── Footer note ── */
.footer-note {
    text-align: center;
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 16px;
    letter-spacing: 0.3px;
}
"""

def build_ui(me: Me) -> gr.Blocks:
    with gr.Blocks(css=CUSTOM_CSS, title=f"Chat with {me.name}") as demo:

        # ── Header ────────────────────────────────────────────────────────────
        gr.HTML(f"""
        <div class="chat-header">
            <h1>Chat with {me.name}</h1>
            <div class="subtitle">
                <span class="dot"></span>Career Digital Twin of Dr. Ahmed Moussa
            </div>
        </div>
        """)

        # ── Chat window ───────────────────────────────────────────────────────
        chatbot = gr.Chatbot(
            type="messages",
            height=480,
            show_label=False,
            avatar_images=(None, "https://api.dicebear.com/7.x/initials/svg?seed=AM&backgroundColor=1a1a2e&textColor=e8b86d"),
            bubble_full_width=False,
        )

        # ── Input row ─────────────────────────────────────────────────────────
        with gr.Row(elem_id="input-row"):
            msg = gr.Textbox(
                placeholder=f"Ask me about {me.name}'s research, projects, or background...",
                show_label=False,
                lines=1,
                scale=9,
                elem_id="msg-input",
                container=False,
            )
            send_btn = gr.Button("Send →", scale=1, elem_id="send-btn")

        # ── Example prompts ───────────────────────────────────────────────────
        gr.HTML("""
        <div class="example-prompts">
            <span class="example-pill">What is your PhD research about?</span>
            <span class="example-pill">Tell me about your publications</span>
            <span class="example-pill">What projects are you working on?</span>
            <span class="example-pill">What are your technical skills?</span>
            <span class="example-pill">How can I collaborate with you?</span>
        </div>
        """)

        gr.HTML(f"""
        <div class="footer-note">
            Responses are AI-generated based on {me.name}'s actual background and documents.
        </div>
        """)

        # ── Event handlers ────────────────────────────────────────────────────
        def respond(message: str, history: list[dict]) -> tuple[list[dict], str]:
            if not message.strip():
                return history, ""
            reply = me.chat(message, history)
            return history + [
                {"role": "user",      "content": message},
                {"role": "assistant", "content": reply},
            ], ""

        msg.submit(respond,     [msg, chatbot], [chatbot, msg])
        send_btn.click(respond, [msg, chatbot], [chatbot, msg])

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    me   = Me()
    demo = build_ui(me)
    demo.launch()
