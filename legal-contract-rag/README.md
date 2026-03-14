# Legal Contract RAG System

A console-based system that answers questions about legal contracts using a multi-agent RAG pipeline.

## Problem

Given a set of legal contracts (NDA, Vendor Services Agreement, SLA, DPA) between Acme Corp and Vendor XYZ, the system lets users ask natural language questions and get grounded answers with citations and risk flags. It supports multi-turn conversations, so follow-up questions like "what about the liability in that agreement?" work as expected.

## Quick Start

Requires Python 3.10+ and an OpenAI API key.

```
git clone <repo-url> && cd legal-contract-rag
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then edit .env and add your OPENAI_API_KEY
python ingest.py              # chunk, embed, and store the contracts
python main.py                # start the interactive console
```

To re-ingest after changing documents: `python ingest.py --clear`

To run the evaluation suite: `python -m evaluation.eval_runner`

## How It Works

When you ask a question, here's what happens:

First, the orchestrator classifies your query. Is it a factual question about one document, a comparison across documents, a risk analysis question, or something out of scope? It also figures out if you're referring to a specific document and resolves any pronouns from conversation history.

Then the retrieval agent searches the vector store for relevant contract clauses. It uses embedding similarity to find the top 5 candidates, then a cross-encoder reranker narrows it down to the top 3 most relevant chunks.

For factual and cross-document questions, the analysis agent takes those chunks and generates an answer, citing the specific document and section for every claim. For risk questions, the risk agent scans the chunks for liability gaps, missing protections, and conflicting terms, rating each risk as HIGH, MEDIUM, or LOW.

The orchestrator also keeps track of conversation history. After every 5 turns, it summarizes the older conversation to keep things manageable.

## Architecture

The **orchestrator** is built as a LangGraph StateGraph. It classifies queries into 4 categories (FACTUAL, CROSS_DOCUMENT, RISK_ANALYSIS, OUT_OF_SCOPE), routes them to the right agent, and manages conversation memory with MemorySaver.

The **retrieval agent** searches ChromaDB using embedding similarity, then optionally reranks results with a cross-encoder. It returns formatted context for the LLM and raw metadata for the console display.

The **analysis agent** sends retrieved chunks and the query to GPT-4o-mini with a prompt that enforces grounding and inline citations. Every factual claim must be backed by a `[Document, Section N -- Title]` reference.

The **risk agent** has the same structure but a different prompt. It focuses on identifying liability exposure, missing protections, conflicting terms, vague language, and compliance gaps from Acme Corp's perspective.

All agents share a single LLM client (`agents/llm.py`) that wraps the OpenAI Chat Completions API.

## Design Choices

**Chunking: clause-level splitting.** I split documents on numbered section headers (1., 2., 3.) so each chunk is one legal clause. Legal questions almost always ask about specific provisions, so keeping clauses intact makes retrieval more precise. If a clause is unusually long (>500 tokens), I sub-split it at paragraph boundaries with a 1-paragraph overlap. The document preamble (parties, dates) is attached as metadata to every chunk so the LLM always knows who the agreement is between. The downside is that very short clauses produce tiny chunks with less context, but for these 4 documents that wasn't a problem.

**Embeddings: OpenAI text-embedding-3-small.** I went with OpenAI's embedding model (1536-dim) over a local model like MiniLM. The quality is better for legal text, and the cost is negligible for a small corpus (~$0.02 per million tokens). The trade-off is an API dependency, but since I'm already using OpenAI for the LLM, it doesn't add a new one.

**Reranking: cross-encoder (ms-marco-MiniLM-L-6-v2).** The bi-encoder retrieval is fast but approximate. Adding a cross-encoder as a second stage improves precision because it sees the query and document together, catching semantic matches that embedding similarity misses. For example, "Is liability capped?" and a clause titled "Limitation of Liability" might not score high on embeddings alone, but the cross-encoder gets it. The trade-off is a local model dependency (sentence-transformers + torch, ~2GB). It can be disabled in `.env` if that's a problem.

**LLM: GPT-4o-mini.** Good balance of quality, speed, and cost for this task. Temperature is set per-agent: 0.1 for the orchestrator and risk agent (need consistency), 0.2 for analysis (slightly more natural answers when synthesizing across clauses).

**Orchestration: LangGraph.** I used LangGraph instead of plain Python because it gives proper state management, conditional routing, and conversation checkpointing. The graph structure makes the pipeline flow explicit. The trade-off is an extra dependency, but it's lightweight and the code is cleaner than wiring it by hand.

**Conversation memory.** Raw conversation history would eat up the context window in long sessions. Every 5 turns, I summarize older history into a few sentences while keeping the last 2 turns verbatim. This preserves key details without bloating the prompt.

**Prompt design.** Each agent has a system prompt (role, rules, examples) and a user prompt (per-query context). I included few-shot examples in the system prompts to stabilize output format, especially for the orchestrator's JSON classification and the citation format. Prompt quality matters a lot here -- a poorly prompted LLM will hallucinate clause numbers or invent risks that don't exist in the text.

## Evaluation

I evaluate 4 things:

**Retrieval quality** (precision, recall, MRR). If the system retrieves the wrong chunks, the answer will be wrong no matter how good the LLM is. I built a golden dataset mapping each of the 17 sample queries to the expected source documents and sections.

**Classification accuracy.** If a risk question gets routed as factual, the user won't see risk flags. I check whether each query is classified into the correct category.

**Citation accuracy.** I parse the inline citations from the answer text and verify they point to documents that were actually retrieved. This catches the LLM inventing citations.

**Answer faithfulness.** Using an LLM-as-judge approach, I send the answer and context to GPT-4o-mini and ask it to score whether every claim is grounded in the context. This is the most approximate metric, but it's the best automated check for hallucination I have.

**Limitations of the evaluation:** 17 queries is a very small test set. The results indicate trends, not statistical significance. The golden sources are manually defined by me, so there may be valid retrieval paths I didn't account for. LLM-as-judge is inherently approximate and can miss subtle hallucinations. There's no human evaluation -- in production I'd add human annotation for a sample of responses. And this is a single-run evaluation with no variance measurement. Running it multiple times would give more reliable numbers.

## Known Limitations

The corpus is 4 documents. I haven't tested with larger or more complex contracts. The chunker expects numbered sections -- contracts with different formatting would need parser changes. There's no PDF or OCR support, only plain text. The system doesn't stream responses, so the user waits for the full answer. There's no authentication or access control. Conversation history doesn't persist across sessions. And the cross-encoder reranker pulls in ~2GB of dependencies (torch); for lighter deployments, disable it via `RERANKING_ENABLED=false` in `.env`.

## Project Structure

```
legal-contract-rag/
  config/settings.py           # all configuration in one place
  data/contracts/              # the 4 .txt contract files
  agents/
    orchestrator.py            # LangGraph StateGraph, query routing
    llm.py                     # shared OpenAI client
    retrieval_agent.py         # vector search + reranking
    analysis_agent.py          # grounded answers with citations
    risk_agent.py              # risk identification and severity rating
  rag/
    chunker.py                 # clause-level document chunking
    embedder.py                # OpenAI embedding wrapper
    vector_store.py            # ChromaDB persistence and search
    reranker.py                # cross-encoder reranking
  prompts/templates.py         # all prompt templates
  evaluation/
    golden_dataset.py          # 17 test queries with expected results
    eval_metrics.py            # precision, recall, MRR, faithfulness scoring
    eval_runner.py             # runs the full evaluation suite
  ingest.py                    # one-time ingestion: chunk, embed, store
  main.py                      # interactive CLI
  requirements.txt
```

## Sample Queries

These show different capabilities:

- "What is the notice period for terminating the NDA?" -- factual, single document
- "Are there conflicting governing laws across agreements?" -- cross-document comparison
- "Is there any unlimited liability in these agreements?" -- risk analysis
- "What about the liability in that agreement?" -- follow-up using conversation context
- "Can you draft a better NDA for me?" -- out of scope, graceful refusal
