NEXUS — Autonomous AI Research Agent

An AI-powered research application that autonomously plans research questions, retrieves web-based information, evaluates evidence and generates structured research reports.

Features

- AI-powered research planning using Google Gemini
- Automated web research using Tavily
- Text chunking and TF-IDF-based evidence retrieval
- Research analysis and comparison
- Structured Markdown report generation
- Downloadable research reports

Technology Stack

- Python 3.14
- Google Gemini API
- Tavily Search API
- Streamlit
- TF-IDF retrieval
- Python-dotenv

Architecture

1. Planner
2. Researcher
3. Evidence Retriever
4. Research Analyst
5. Report Synthesizer

Run Locally

Install dependencies:

"python -m pip install -r requirements.txt"

Start the application:

"python -m streamlit run app.py"

Configure your Gemini and Tavily API keys in a local ".env" file.

Note

The current retrieval implementation uses TF-IDF and cosine similarity. The workflow is orchestrated through Python functions.

## Author

Prathisha Venkatesh