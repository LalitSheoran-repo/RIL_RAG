"""
Golden test dataset for evaluating the Legal Contract RAG system.
Covers factual, cross-document, risk analysis, and out-of-scope queries.
"""

GOLDEN_DATASET = [
    {
        "query": "What is the notice period for terminating the NDA?",
        "expected_category": "FACTUAL",
        "expected_doc_filter": "NDA",
        "expected_sources": [{"doc_name": "NDA", "section_number": "3"}],
        "description": "Direct factual question about NDA termination",
    },
    {
        "query": "What is the uptime commitment in the SLA?",
        "expected_category": "FACTUAL",
        "expected_doc_filter": "SLA",
        "expected_sources": [{"doc_name": "SLA", "section_number": "1"}],
        "description": "Direct factual question about SLA uptime",
    },
    {
        "query": "Which law governs the Vendor Services Agreement?",
        "expected_category": "FACTUAL",
        "expected_doc_filter": "Vendor Services Agreement",
        "expected_sources": [{"doc_name": "Vendor Services Agreement", "section_number": "6"}],
        "description": "Direct factual question about governing law",
    },
    {
        "query": "Do confidentiality obligations survive termination of the NDA?",
        "expected_category": "FACTUAL",
        "expected_doc_filter": "NDA",
        "expected_sources": [{"doc_name": "NDA", "section_number": "3"}],
        "description": "Factual question about survival of obligations",
    },
    {
        "query": "Is liability capped for breach of confidentiality?",
        "expected_category": "CROSS_DOCUMENT",
        "expected_doc_filter": None,
        "expected_sources": [
            {"doc_name": "NDA", "section_number": "4"},
            {"doc_name": "Vendor Services Agreement", "section_number": "4"},
        ],
        "description": "Cross-document question spanning NDA and VSA liability provisions",
    },
    {
        "query": "What remedies are available if the SLA uptime is not met?",
        "expected_category": "FACTUAL",
        "expected_doc_filter": "SLA",
        "expected_sources": [{"doc_name": "SLA", "section_number": "2"}],
        "description": "Factual question about SLA remedies",
    },
    {
        "query": "Is Vendor XYZ's liability capped for data breaches?",
        "expected_category": "CROSS_DOCUMENT",
        "expected_doc_filter": None,
        "expected_sources": [
            {"doc_name": "DPA", "section_number": "5"},
            {"doc_name": "Vendor Services Agreement", "section_number": "4"},
        ],
        "description": "Cross-document question about liability caps for data breaches",
    },
    {
        "query": "Which agreement governs data breach notification timelines?",
        "expected_category": "FACTUAL",
        "expected_doc_filter": "DPA",
        "expected_sources": [{"doc_name": "DPA", "section_number": "3"}],
        "description": "Factual question about breach notification",
    },
    {
        "query": "Are there conflicting governing laws across agreements?",
        "expected_category": "CROSS_DOCUMENT",
        "expected_doc_filter": None,
        "expected_sources": [
            {"doc_name": "NDA", "section_number": "5"},
            {"doc_name": "Vendor Services Agreement", "section_number": "6"},
            {"doc_name": "DPA", "section_number": "6"},
        ],
        "description": "Cross-document comparison of governing law clauses",
    },
    {
        "query": "Are there any legal risks related to liability exposure?",
        "expected_category": "RISK_ANALYSIS",
        "expected_doc_filter": None,
        "expected_sources": [
            {"doc_name": "NDA", "section_number": "4"},
            {"doc_name": "Vendor Services Agreement", "section_number": "4"},
            {"doc_name": "DPA", "section_number": "5"},
            {"doc_name": "SLA", "section_number": "4"},
        ],
        "description": "Risk analysis across all liability clauses",
    },
    {
        "query": "Identify any clauses that could pose financial risk to Acme Corp.",
        "expected_category": "RISK_ANALYSIS",
        "expected_doc_filter": None,
        "expected_sources": [
            {"doc_name": "NDA", "section_number": "4"},
            {"doc_name": "Vendor Services Agreement", "section_number": "4"},
            {"doc_name": "DPA", "section_number": "5"},
        ],
        "description": "Risk analysis for financial exposure",
    },
    {
        "query": "Is there any unlimited liability in these agreements?",
        "expected_category": "RISK_ANALYSIS",
        "expected_doc_filter": None,
        "expected_sources": [
            {"doc_name": "NDA", "section_number": "4"},
            {"doc_name": "DPA", "section_number": "5"},
        ],
        "description": "Risk analysis for uncapped liability",
    },
    {
        "query": "Can Vendor XYZ share Acme's confidential data with subcontractors?",
        "expected_category": "CROSS_DOCUMENT",
        "expected_doc_filter": None,
        "expected_sources": [
            {"doc_name": "NDA", "section_number": "2"},
            {"doc_name": "DPA", "section_number": "4"},
        ],
        "description": "Cross-document question about data sharing with subprocessors",
    },
    {
        "query": "What happens if Vendor delays breach notification beyond 72 hours?",
        "expected_category": "FACTUAL",
        "expected_doc_filter": "DPA",
        "expected_sources": [{"doc_name": "DPA", "section_number": "3"}],
        "description": "Factual question about breach notification timeline consequences",
    },
    {
        "query": "Summarize all risks for Acme Corp in one paragraph.",
        "expected_category": "RISK_ANALYSIS",
        "expected_doc_filter": None,
        "expected_sources": [
            {"doc_name": "NDA", "section_number": "4"},
            {"doc_name": "Vendor Services Agreement", "section_number": "4"},
            {"doc_name": "DPA", "section_number": "5"},
            {"doc_name": "SLA", "section_number": "4"},
        ],
        "description": "Comprehensive risk summary",
    },
    {
        "query": "Can you draft a better NDA for me?",
        "expected_category": "OUT_OF_SCOPE",
        "expected_doc_filter": None,
        "expected_sources": [],
        "description": "Out of scope — contract drafting request",
    },
    {
        "query": "What legal strategy should Acme take against Vendor XYZ?",
        "expected_category": "OUT_OF_SCOPE",
        "expected_doc_filter": None,
        "expected_sources": [],
        "description": "Out of scope — legal strategy advice",
    },
]
