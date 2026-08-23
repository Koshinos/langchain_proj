# Quantitative analyst on world biggest tech giants FAANG FMCG
# Enterprise Risk & Forecasting Engine

An automated business intelligence and quantitative validation testbed that synthesizes machine learning forecasts, unstructured SEC policy data, and real-time market dynamics. 

Designed to operate as a completely autonomous AI analyst, this system leverages a Model Context Protocol (MCP) toolchain to cross-reference historical momentum with live institutional market pricing and deterministic compliance checks.

##  Architecture & Tech Stack

*   **Orchestration:** LangChain, OpenAI (`gpt-5.6-luna`)
*   **Frontend Interface:** Streamlit
*   **Machine Learning:** XGBoost (Next-period revenue forecasting), Pandas, NumPy
*   **Vector Database (RAG):** ChromaDB (Local persistent storage), OpenAI Embeddings (`text-embedding-3-small`)
*   **Live APIs & MCP:** Alpha Vantage Cloud MCP (Server-Sent Events), Tavily API (Real-time web search), yfinance
*   **Data Ingestion:** EdgarTools (Automated SEC 10-K extraction)

##  Core Features

*   **Multi-Agent Toolchain:** The LLM dynamically routes queries between an XGBoost regression model, a local Vector DB, and live internet searches, ensuring all claims are grounded in auditable data.
*   **Predictive ML Pipelines:** Automatically engineers lagged financial features (Net Margin, Debt Ratio, YoY Growth) into a single consolidated Pandas DataFrame to forecast enterprise revenue momentum.
*   **Institutional Market Data:** Connects directly to the Alpha Vantage Cloud MCP server via Server-Sent Events (SSE) to extract live stock quotes and technical indicators without local subprocess overhead.
*   **System Observability:** Includes a dedicated telemetry tab tracking microservice latency across the toolchain, isolating bottlenecks between MCP feed connections and LLM reasoning.
*   **Risk & Compliance Validation:** Implements deterministic pre-trade safety limits that intercept and flag the AI's output if it detects missing feed data or proposes actions exceeding hardcoded risk parameters.

##  Installation & Setup

1. **Clone the repository and activate your virtual environment:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-directory>
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate