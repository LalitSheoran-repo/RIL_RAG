"""
Scoring functions for all 4 evaluation layers.

- Retrieval Precision/Recall: are the right chunks retrieved?
- MRR: is the most relevant chunk ranked first?
- Classification Accuracy: is the orchestrator routing correctly?
- Citation Accuracy: do answer citations point to valid retrieved sources?
- Faithfulness (LLM-as-judge): does the answer only use info from context?
"""

import json
import re


def retrieval_precision_at_k(retrieved_sources: list[dict], expected_sources: list[dict]) -> float:
    """Fraction of retrieved chunks that are relevant."""
    if not retrieved_sources:
        return 0.0

    expected_pairs = {(s["doc_name"], s["section_number"]) for s in expected_sources}
    relevant = sum(
        1 for s in retrieved_sources
        if (s.get("metadata", s).get("doc_name"), s.get("metadata", s).get("section_number")) in expected_pairs
    )
    return relevant / len(retrieved_sources)


def retrieval_recall_at_k(retrieved_sources: list[dict], expected_sources: list[dict]) -> float:
    """Fraction of expected chunks that were actually retrieved."""
    if not expected_sources:
        return 1.0

    retrieved_pairs = {
        (s.get("metadata", s).get("doc_name"), s.get("metadata", s).get("section_number"))
        for s in retrieved_sources
    }
    found = sum(1 for s in expected_sources if (s["doc_name"], s["section_number"]) in retrieved_pairs)
    return found / len(expected_sources)


def mean_reciprocal_rank(retrieved_sources: list[dict], expected_sources: list[dict]) -> float:
    """1 / rank of the first relevant result. Returns 0.0 if none found."""
    if not expected_sources:
        return 1.0

    expected_pairs = {(s["doc_name"], s["section_number"]) for s in expected_sources}
    for i, s in enumerate(retrieved_sources, start=1):
        meta = s.get("metadata", s)
        if (meta.get("doc_name"), meta.get("section_number")) in expected_pairs:
            return 1.0 / i
    return 0.0


def classification_accuracy(actual_category: str, expected_category: str) -> float:
    """Exact match: 1.0 if correct, 0.0 if not."""
    return 1.0 if actual_category == expected_category else 0.0


def citation_accuracy(answer_text: str, retrieved_sources: list[dict]) -> float:
    """Fraction of parsed citations that match a retrieved source."""
    pattern = r"\[([^,\]]+),\s*Section\s*(\d+)(?:\s*—\s*[^\]]+)?\]"
    citations = re.findall(pattern, answer_text)

    if not citations:
        return 1.0

    retrieved_pairs = {
        (s.get("metadata", s).get("doc_name"), s.get("metadata", s).get("section_number"))
        for s in retrieved_sources
    }

    verified = sum(1 for doc, sec in citations if (doc.strip(), sec.strip()) in retrieved_pairs)
    return verified / len(citations)


def faithfulness_check(answer: str, context: str, llm_client) -> dict:
    """LLM-as-judge evaluation for answer grounding."""
    system = (
        "You are an evaluation judge. Your task is to assess whether an answer "
        "is fully grounded in the provided context. Check if every factual claim "
        "in the answer is supported by the context."
    )
    user = f"""Context:
{context}

Answer to evaluate:
{answer}

Evaluate the answer on these criteria:
1. FAITHFULNESS: Is every claim in the answer supported by the context? (score 0.0 to 1.0)
2. HALLUCINATION: Does the answer contain any information NOT in the context? (yes/no)
3. COMPLETENESS: Does the answer address the question using all relevant info from context? (score 0.0 to 1.0)

Respond ONLY with valid JSON:
{{"faithfulness_score": 0.0, "has_hallucination": false, "completeness_score": 0.0, "explanation": "brief explanation"}}"""

    try:
        response = llm_client.call(system_prompt=system, user_prompt=user, temperature=0.0)
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(cleaned)
    except (json.JSONDecodeError, Exception):
        return {
            "faithfulness_score": 0.0,
            "has_hallucination": True,
            "completeness_score": 0.0,
            "explanation": "Failed to parse judge response",
        }
