import os
from openai import AzureOpenAI
from dotenv import load_dotenv

from llm.prompts import SYSTEM_PROMPT

load_dotenv()

endpoint = "https://policydoc-openai.openai.azure.com/"
model_name = "gpt-4.1-mini"
deployment = "gpt-4.1-mini"

subscription_key = os.getenv("OPENAI_API_KEY")
api_version = "2024-12-01-preview"

client = AzureOpenAI(
    api_version=api_version,
    azure_endpoint=endpoint,
    api_key=subscription_key,
)


def build_context(retrieved_docs: list[dict]) -> str:
    """Format ranked records into context while preserving their source IDs."""
    return "\n\n".join(
        f"Source ID: {(doc.get('metadata') or {}).get('source_id', doc['id'])}\n"
        f"Content: {doc['text']}"
        for doc in retrieved_docs
    )


def generate_answer(query: str, retrieved_docs: list):

    if not retrieved_docs:
        return {
            "answer": "I don't have sufficient information to answer this question.",
            "citations": [],
            "insufficient_context": True,
            "usage": None,
        }

    context = build_context(retrieved_docs)

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": f"{SYSTEM_PROMPT}",
            },
            {
                "role": "user",
                "content": f"""
        Context:
        {context}

        User Question:
        {query}

        Provide an answer based only on the context.
        """,
            },
        ],
    )

    answer = response.choices[0].message.content or ""
    source_ids = [
        str((doc.get("metadata") or {}).get("source_id", doc["id"]))
        for doc in retrieved_docs
    ]
    citations = list(dict.fromkeys(source_id for source_id in source_ids if source_id in answer))
    insufficient_context = "I don't have sufficient information" in answer

    return {
        "answer": answer,
        "citations": citations,
        "insufficient_context": insufficient_context,
        "usage": response.usage.model_dump() if response.usage else None,
    }


import os
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv(override=True)

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
api_version = os.getenv("AZURE_OPENAI_API_VERSION")

if not all([endpoint, api_key, deployment, api_version]):
    raise ValueError("Missing Azure OpenAI configuration")

client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)


def test_connection():
    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "user", "content": "Reply with: Azure connection successful"}
        ],
        temperature=0,
    )

    return response.choices[0].message.content
