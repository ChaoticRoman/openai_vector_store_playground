"""Playing with example here:

https://developers.openai.com/cookbook/examples/file_search_responses
"""

import os
import base64
from pprint import pprint

from openai import OpenAI

# Basic client setup

def load_key():
    if "OPENAI_API_KEY" not in os.environ:
        api_key_path = os.path.join(os.path.dirname(__file__), ".api_key")
        with open(api_key_path, "r") as f:
            os.environ["OPENAI_API_KEY"] = f.read().strip()

load_key()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

# Create vector store

def create_vector_store(store_name: str) -> dict:
    try:
        vector_store = client.vector_stores.create(name=store_name)
        details = {
            "id": vector_store.id,
            "name": vector_store.name,
            "created_at": vector_store.created_at,
            "file_count": vector_store.file_counts.completed
        }
        print("Vector store created:", details)
        return details
    except Exception as e:
        print(f"Error creating vector store: {e}")
        return {}

store_name = "example_store"
vector_store_details = {'id': 'vs_69826bed7d048191892cb7b330164898'}  #create_vector_store(store_name)

# Upload a file to vector store

def upload_single_pdf(file_path: str, vector_store_id: str):
    file_name = os.path.basename(file_path)
    try:
        file_response = client.files.create(file=open(file_path, 'rb'), purpose="assistants")
        attach_response = client.vector_stores.files.create(
            vector_store_id=vector_store_id,
            file_id=file_response.id
        )
        return {"file": file_name, "status": "success"}
    except Exception as e:
        print(f"Error with {file_name}: {str(e)}")
        return {"file": file_name, "status": "failed", "error": str(e)}
    
fn = "Roman-Pavelka-CV.pdf"
# upload_single_pdf(fn, vector_store_details["id"])

# Query the vector store
# NOTE: It did not worked immendiately after creating the vector store

query = (
    "Provide story of life of Roman Pavelka. Use information in his CV,"
    " find there URL of his personal website and check sections of his site as well."
    " Explain your reasoning in detail.")

response = client.responses.create(
    input=query,
    model="gpt-5.2",
    text={"verbosity": "high"},
    reasoning={"effort": "xhigh", "summary": "detailed"},
    tools=[
        {
            "type": "file_search",
            "vector_store_ids": [vector_store_details['id']],
        },
        {
            "type": "web_search"  # let's try this as well
        }
    ],
    tool_choice="required",
    parallel_tool_calls=False,  # to enfoce using the file_search first
    max_tool_calls=10,
    include=["web_search_call.action.sources", "file_search_call.results"],
)


def render_output_item(o) -> str:
    t = getattr(o, "type", None)

    if t == "message":
        # assistant message; content is a list of parts (text, refusals, etc.)
        parts = []
        for part in getattr(o, "content", []) or []:
            if getattr(part, "type", None) == "output_text":
                parts.append(part.text)
            else:
                # fallback for other content types
                parts.append(f"[{getattr(part, 'type', 'unknown_part')}] {part}")
        return ("[Message]\n"
                + "\n".join(parts).strip())

    if t == "file_search_call":
        queries = getattr(o, "queries", [])
        status = getattr(o, "status", None)
        return ("[File search]\n"
                f"status={status} queries={queries}")

    if t == "web_search_call":
        return ("[Web Search]\n"
                f"status={o.status} query={getattr(o, 'query', None)!r}\n"
                f"query={getattr(o, 'sources', None)!r}")

    if t == "function_call":
        return f"[Function Call] {o.name}({o.arguments})"

    if t == "reasoning":
        return ("[Reasoning]\n"
                + "\n".join(f"[Summary]\n{s.text}" for s in o.summary).strip())


    # Generic fallback (unknown/new types)
    return f"[{t or 'unknown'}] {o!r}"


for item in response.output:
    print(render_output_item(item).strip() + "\n\n")
