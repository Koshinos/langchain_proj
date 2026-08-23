import os
import pandas as pd
from dotenv import load_dotenv

# 1. Updated Core Imports
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# The new tool imports
from langchain_core.tools import create_retriever_tool, tool
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from tavily import TavilyClient

# Import edgartools for dynamic SEC fetching
from edgar import Company, set_identity


# ---------------------------------------------------------
# 1. Unstructured Data Ingestion (Smart Incremental Caching)
# ---------------------------------------------------------
def load_edgar_10k_as_documents(ticker: str):
    print(f"Fetching latest 10-K for {ticker} directly from SEC EDGAR...")
    company = Company(ticker)
    filings = company.get_filings(form="10-K")
    if not filings:
        raise ValueError(f"No 10-K filings found for {ticker}")

    filing = filings[0]
    return [
        Document(page_content=filing.text(), metadata={"source": f"SEC_{ticker}_10-K"})
    ]


script_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(script_dir, ".env"))
set_identity(os.environ.get("SEC_IDENTITY", "LangChain Agent your.email@example.com"))
db_path = os.path.join(script_dir, "chroma_db")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Initialize Chroma pointed at your local directory
vectorstore = Chroma(persist_directory=db_path, embedding_function=embeddings)

# Master list of all portfolio tickers
portfolio_tickers = [
    # Original Tech & Mining
    "AAPL",
    "MSFT",
    "NVDA",
    "BTDR",
    "COIN",
    "XYZ",
    "MARA",
    # Cloud, Edge & Cyber / Enterprise Data
    "NET",
    "SNOW",
    "PLTR",
    "CRWD",
    "DDOG",
    "ORCL",
    "CSCO",
    # Semiconductor & Hardware Infrastructure
    "HPQ",
    "DELL",
    "INTC",
    "AMD",
    "QCOM",
    # Big Tech Platforms
    "GOOGL",
    "META",
    "AMZN",
    "IBM",
    # Global Payments & Digital Finance
    "V",
    "MA",
    "PYPL",
    "FISV",
    # Consumer Goods & Manufacturing
    "PG",
    "EL",
    "COTY",
    "IFF",
]

# 1. Inspect existing metadata in bounded pages. Fetching the whole collection at
# once can exceed SQLite's maximum number of query variables.
existing_sources = set()
metadata_page_size = 500
offset = 0
while True:
    page = vectorstore.get(
        include=["metadatas"], limit=metadata_page_size, offset=offset
    )
    metadatas = page.get("metadatas") or []
    existing_sources.update(meta.get("source") for meta in metadatas if meta)
    if len(metadatas) < metadata_page_size:
        break
    offset += metadata_page_size

# 2. Determine which tickers are missing
missing_tickers = [
    ticker
    for ticker in portfolio_tickers
    if f"SEC_{ticker}_10-K" not in existing_sources
]

# 3. Only fetch and embed the missing tickers
if missing_tickers:
    print(f"Found {len(existing_sources)} existing filings in Chroma.")
    print(f"Fetching {len(missing_tickers)} new companies: {missing_tickers}")

    new_docs = []
    for ticker in missing_tickers:
        try:
            company_docs = load_edgar_10k_as_documents(ticker)
            new_docs.extend(company_docs)
        except Exception as e:
            print(f"Failed to fetch {ticker}: {e}")

    if new_docs:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        new_chunks = text_splitter.split_documents(new_docs)

        print(f"Adding {len(new_chunks)} new chunks to ChromaDB in batches...")

        # Set a safe batch size strictly under the 5,461 limit
        batch_size = 5000

        for i in range(0, len(new_chunks), batch_size):
            batch = new_chunks[i : i + batch_size]
            vectorstore.add_documents(batch)
            print(
                f"Added batch {(i // batch_size) + 1} of {(len(new_chunks) + batch_size - 1) // batch_size}..."
            )

        print("Incremental update complete.")
else:
    print("All portfolio tickers are already stored in ChromaDB. Skipping downloads.")

retriever = vectorstore.as_retriever(search_kwargs={"k": 40})

# ---------------------------------------------------------
# 2. Structured Data Ingestion (CSV to Pandas)
# ---------------------------------------------------------
csv_path = os.path.join(script_dir, "data", "SEC_DATA_EDGAR_3 - Sheet1.csv")
df = pd.read_csv(csv_path, engine="pyarrow")
df["Fiscal Year"] = pd.to_datetime(df["Fiscal Year"], format="%Y")

# ---------------------------------------------------------
# 3. Define the Agent's Tools (The Modern & Safe Approach)
# ---------------------------------------------------------


# Tool A: The Secure DataFrame Analyzer
@tool
def get_financial_metric(company: str, year: int, metric: str) -> str:
    """Use this tool to look up structured financial numbers from the SEC dataset.
    Args:
        company (str): The company name (e.g., 'Apple', 'Microsoft').
        year (int): The fiscal year (e.g., 2020, 2021, 2022).
        metric (str): The metric to look up. Valid options are: 'Total Reve', 'Net Incom', 'Total Asse', 'Total Liabi', 'Cash Flow'.
    """
    try:
        # This safely filters the global 'df' without allowing arbitrary code execution
        filtered_df = df[
            (df["Company"].str.contains(company, case=False))
            & (df["Fiscal Year"].dt.year == year)
        ]
        if filtered_df.empty:
            return f"No data found for {company} in {year}."

        value = filtered_df.iloc[0][metric]
        return f"{company}'s {metric} in {year} was {value}."
    except Exception as e:
        return f"Error retrieving data: {str(e)}"


# Tool B: The RAG Retriever
rag_tool = create_retriever_tool(
    retriever,
    name="SEC_Policy_RAG",
    description="Use this tool to search the unstructured text of SEC 10-K filings to find policies, risks, and strategic disclosures.",
)

# Tool C: Live Web Search (Tavily)
tavily_client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))


@tool
def search_live_web(query: str) -> str:
    """Use this tool to search the live web for current events, news, and real-time information."""
    try:
        response = tavily_client.search(query=query)
        results = response.get("results", [])
        formatted_results = "\n".join(
            [
                f"- {res['title']}: {res['content']} (Source: {res['url']})"
                for res in results
            ]
        )
        return (
            formatted_results
            if formatted_results
            else "No relevant search results found."
        )
    except Exception as e:
        return f"Error during web search: {str(e)}"


# Add all three tools to the agent's toolkit
tools = [get_financial_metric, rag_tool, search_live_web]

# ---------------------------------------------------------
# 4. Initialize and Execute the LangGraph Routing Agent
# ---------------------------------------------------------
llm = ChatOpenAI(model="gpt-5.6-luna", temperature=0.7, reasoning_effort="none")

# Enforce strict citation protocols for the compliance workflow
system_instruction = """
You are a Risk Services AI Analyst. 
MANDATORY AUDIT RULE: Every claim, financial metric, and risk factor you output MUST be immediately followed by an inline citation bracket detailing the exact tool and data source used.
Example: 'Revenue was $394B [Source: get_financial_metric, DataFrame] and they face tariff risks [Source: SEC_Policy_RAG, SEC_AAPL_10-K].'
Do not generate any claims without a bracketed citation.
"""

agent_executor = create_agent(model=llm, tools=tools)

# Execute the automated Threat Matrix workflow
user_query = (
    "Execute the Threat Matrix Protocol for Cloudflare (NET) and HP (HPQ):\n"
    "1. Query SEC_Policy_RAG for their top 2 cloud infrastructure, global network, or physical hardware supply chain risks.\n"
    "2. For EACH risk identified, execute a live web search to find news from the last 30 days.\n"
    "3. Synthesize the findings into a highly structured, audited report."
)

print("Agent orchestrating tools and analyzing data...")
response = agent_executor.invoke(
    {"messages": [SystemMessage(content=system_instruction), ("user", user_query)]}
)

print("\n--- FINAL AUDITED REPORT ---")
print(response["messages"][-1].content)
