import json

from llm.llm import client, deployment
from llm.llm import build_context


def evaluate_generation(query: str, retrieved_docs: list, generated_result: dict):

    context = build_context(retrieved_docs)

    answer = generated_result["answer"]

    citations = generated_result["citations"]

    prompt = f"""
    You are evaluating a RAG application.

    Question:
    {query}

    Retrieved Context:
    {context}

    Generated Answer:
    {answer}

    Generated Citations:
    {citations}

    Evaluate the response on these dimensions:

    1. Faithfulness:
       Are all factual claims supported by context?

    2. Answer Relevance:
       Does the answer address the user's question?

    3. Citation Correctness:
       Do the cited source IDs support the answer?

    Give each metric a score between 0 and 1.

    Return JSON only:

    {{
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
        "citation_correctness": 0.0,
        "reason": "Brief explanation"
    }}
    """

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict evaluator. "
                    "Judge only using the supplied context."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    evaluation = json.loads(response.choices[0].message.content)

    metrics = ["faithfulness", "answer_relevance", "citation_correctness"]

    # Validate judge scores
    for metric in metrics:
        score = float(evaluation[metric])

        if not 0 <= score <= 1:
            raise ValueError(f"Invalid evaluation score: {metric}")

        evaluation[metric] = score

    return evaluation
