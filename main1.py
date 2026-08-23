import os
import pandas as pd
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# 1. Updated Core Imports
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# The new tool imports
from langchain_core.tools import create_retriever_tool, tool
from langchain.agents import create_agent

from langchain_tavily import TavilySearch
from tavily import TavilyClient


# -------s--------------------------------------------------
# 1. Unstructured Data Ingestion
# ---------------------------------------------------------
def load_html_as_langchain_documents(file_path: str):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
        soup = BeautifulSoup(file, "html.parser")

    text = soup.get_text(separator="\n", strip=True)
    return [Document(page_content=text, metadata={"source": file_path})]


# 1. Get the absolute directory where main.py is located
script_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(script_dir, ".env"))

# 2. Join it securely with your data folder and the filing name
filing_path = os.path.join(script_dir, "data", "apple_10k_2025.htm")

# 3. Load the document
docs = load_html_as_langchain_documents(filing_path)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=os.path.join(script_dir, "chroma_db"),
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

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
# We replace the deprecated Python REPL with a strictly controlled @tool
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
# ---------------------------------------------------------
# 4. Initialize and Execute the Routing Agent
# ---------------------------------------------------------
llm = ChatOpenAI(
    model="gpt-5.6-luna", temperature=0.7, model_kwargs={"reasoning_effort": "none"}
)

agent_executor = create_agent(model=llm, tools=tools)

# Execute a query that requires all three tools to work together
user_query = (
    "What was Apple's Total Revenue in 2025? "
    "What were their primary supply chain risks listed in that 10-K? "
    "Finally, search the live web to see if any of those specific supply chain risks have materialized in the news recently."
)

print("Thinking...")
response = agent_executor.invoke({"messages": [("user", user_query)]})

print("\n--- FINAL ANSWER ---")
print(response["messages"][-1].content)
