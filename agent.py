import os
import json
import re
import math

from collections import Counter
from typing import TypedDict, List, Dict, Any

from dotenv import load_dotenv
from google import genai
from tavily import TavilyClient


# ==================================================
# 1. LOAD API KEYS
# ==================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GEMINI_API_KEY or not TAVILY_API_KEY:
    raise ValueError(
        "Missing API keys. Please check your .env file."
    )

llm = genai.Client(api_key=GEMINI_API_KEY)
search_client = TavilyClient(api_key=TAVILY_API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"


# ==================================================
# 2. SHARED AGENT STATE
# ==================================================

class ResearchState(TypedDict):
    question: str
    research_plan: List[str]
    sources: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]
    analysis: str
    final_report: str


# ==================================================
# 3. GEMINI HELPER
# ==================================================

def ask_gemini(prompt: str) -> str:

    response = llm.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text.strip()


# ==================================================
# 4. PLANNER AGENT
# ==================================================

def planner_agent(state: ResearchState):

    question = state["question"]

    prompt = f"""
You are an expert AI research planning agent.

Break the following research question into
exactly three specific research subquestions.

Main research question:
{question}

Return ONLY valid JSON:

{{
    "subquestions": [
        "First research question",
        "Second research question",
        "Third research question"
    ]
}}
"""

    response = ask_gemini(prompt)

    match = re.search(r"\{.*\}", response, re.DOTALL)

    if not match:
        raise ValueError("Could not parse research plan.")

    data = json.loads(match.group())

    questions = data.get("subquestions", [])

    if not isinstance(questions, list) or len(questions) != 3:
        raise ValueError("Planner must return exactly three questions.")

    return {"research_plan": questions}


# ==================================================
# 5. RESEARCH AGENT
# ==================================================

def research_agent(state: ResearchState):

    all_sources = []

    for query in state["research_plan"]:

        result = search_client.search(
            query=query,
            search_depth="advanced",
            max_results=4,
            include_raw_content=True
        )

        for item in result.get("results", []):

            content = (
                item.get("raw_content")
                or item.get("content")
                or ""
            )

            if not content.strip():
                continue

            all_sources.append({
                "title": item.get("title", "Untitled"),
                "url": item.get("url", ""),
                "content": content[:12000],
                "query": query
            })

    # Remove duplicate URLs.
    unique_sources = {}

    for source in all_sources:

        url = source["url"]

        if url:
            unique_sources[url] = source

    sources = list(unique_sources.values())

    if not sources:
        raise ValueError("No usable research sources found.")

    return {"sources": sources}


# ==================================================
# 6. TEXT PROCESSING
# ==================================================

def tokenize(text: str) -> List[str]:

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    stop_words = {
        "the", "is", "are", "was", "were",
        "a", "an", "and", "or", "of", "to",
        "in", "on", "for", "with", "by",
        "from", "that", "this", "it", "as",
        "be", "at", "which", "their", "has",
        "have", "had", "not", "but", "also"
    }

    return [
        word for word in words
        if word not in stop_words and len(word) > 1
    ]


# ==================================================
# 7. TF-IDF RETRIEVAL AGENT
# ==================================================

def retrieval_agent(state: ResearchState):

    chunks = []
    metadata = []

    # Split source documents into overlapping chunks.
    for source in state["sources"]:

        words = source["content"].split()

        chunk_size = 180
        overlap = 30
        start = 0

        while start < len(words):

            piece = words[start:start + chunk_size]

            if len(piece) >= 30:

                chunks.append(" ".join(piece))

                metadata.append({
                    "title": source["title"],
                    "url": source["url"]
                })

            start += chunk_size - overlap

    if not chunks:
        raise ValueError("No document chunks were created.")

    # Tokenize all chunks.
    tokenized_chunks = [
        tokenize(chunk) for chunk in chunks
    ]

    query_tokens = tokenize(state["question"])

    if not query_tokens:
        raise ValueError("Research question has no searchable terms.")

    # Calculate document frequency.
    document_frequency = Counter()

    for tokens in tokenized_chunks:
        document_frequency.update(set(tokens))

    total_documents = len(tokenized_chunks)

    # Calculate TF-IDF similarity using cosine similarity.
    query_counts = Counter(query_tokens)

    def make_vector(tokens):

        counts = Counter(tokens)
        vector = {}

        for word, count in counts.items():

            tf = count / max(len(tokens), 1)

            idf = math.log(
                (1 + total_documents)
                / (1 + document_frequency[word])
            ) + 1

            vector[word] = tf * idf

        return vector

    query_vector = make_vector(query_tokens)

    query_norm = math.sqrt(
        sum(value ** 2 for value in query_vector.values())
    )

    ranked_evidence = []

    for index, tokens in enumerate(tokenized_chunks):

        chunk_vector = make_vector(tokens)

        chunk_norm = math.sqrt(
            sum(value ** 2 for value in chunk_vector.values())
        )

        dot_product = sum(
            query_vector.get(word, 0) * value
            for word, value in chunk_vector.items()
        )

        if query_norm == 0 or chunk_norm == 0:
            similarity = 0.0
        else:
            similarity = dot_product / (
                query_norm * chunk_norm
            )

        ranked_evidence.append({
            "text": chunks[index],
            "title": metadata[index]["title"],
            "url": metadata[index]["url"],
            "score": similarity
        })

    # Retrieve the 12 most relevant chunks.
    ranked_evidence.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    evidence = ranked_evidence[:12]

    if not evidence or evidence[0]["score"] == 0:
        raise ValueError(
            "No relevant evidence matched the research question."
        )

    return {"evidence": evidence}


# ==================================================
# 8. ANALYSIS AGENT
# ==================================================

def analysis_agent(state: ResearchState):

    evidence_text = ""

    for i, item in enumerate(state["evidence"]):

        evidence_text += f"""
SOURCE {i + 1}

Title: {item['title']}
URL: {item['url']}

Evidence:
{item['text']}

Retrieval score: {item['score']:.3f}

"""

    prompt = f"""
You are a critical AI research analyst.

Research question:
{state['question']}

Research plan:
{state['research_plan']}

Retrieved evidence:
{evidence_text}

Analyse the evidence and produce:

1. Main findings.
2. Agreements between sources.
3. Disagreements and conflicting evidence.
4. Limitations of the available evidence.
5. Important unanswered questions.

Do not invent facts.

Clearly distinguish evidence from interpretation.
Mention when the available evidence is insufficient.
Use source numbers when discussing evidence.
"""

    analysis = ask_gemini(prompt)

    return {"analysis": analysis}


# ==================================================
# 9. SYNTHESIS AGENT
# ==================================================

def synthesis_agent(state: ResearchState):

    source_list = ""

    for i, source in enumerate(state["sources"]):

        source_list += f"""
[{i + 1}] {source['title']}
URL: {source['url']}
"""

    prompt = f"""
You are a professional academic research report writer.

Research question:
{state['question']}

Research plan:
{state['research_plan']}

Research analysis:
{state['analysis']}

Available sources:
{source_list}

Write a detailed professional research report in Markdown.

Use these headings:

# Research Report

## Executive Summary

## Research Objectives

## Methodology

## Key Findings

## Comparative Analysis

## Conflicting Evidence

## Limitations

## Conclusion

## References

Citation rules:

- Cite sources using [1], [2], etc.
- Use only the supplied sources.
- Do not invent references.
- Only cite sources when the supplied evidence supports the statement.
- Acknowledge weak or insufficient evidence.
- Do not fabricate statistics or findings.
- Use professional academic language.

Make the report detailed and structured.
"""

    report = ask_gemini(prompt)

    return {"final_report": report}


# ==================================================
# 10. RUN AUTONOMOUS RESEARCH WORKFLOW
# ==================================================

def run_research(question: str):

    if not question.strip():
        raise ValueError("Please enter a research question.")

    # Stage 1: Plan the research
    state = {
        "question": question,
        "research_plan": [],
        "sources": [],
        "evidence": [],
        "analysis": "",
        "final_report": ""
    }

    state.update(planner_agent(state))

    # Stage 2: Search the web
    state.update(research_agent(state))

    # Stage 3: Retrieve relevant evidence
    state.update(retrieval_agent(state))

    # Stage 4: Analyse evidence
    state.update(analysis_agent(state))

    # Stage 5: Generate final report
    state.update(synthesis_agent(state))

    return state