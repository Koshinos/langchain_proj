import os
import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
from dotenv import load_dotenv

# LangChain & Tools
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.tools import create_retriever_tool, tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.agents import create_agent
from tavily import TavilyClient
from edgar import Company, set_identity

# ---------------------------------------------------------
# 0. Global Setup & Master Portfolio
# ---------------------------------------------------------
st.set_page_config(page_title="Enterprise Risk & Forecasting Engine", layout="wide")

script_dir = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in locals()
    else os.getcwd()
)
load_dotenv(os.path.join(script_dir, ".env"))

set_identity("Enterprise Risk AI user@example.com")
tavily_client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))

PORTFOLIO_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "META",
    "AMZN",
    "IBM",
    "XYZ",
    "SNOW",
    "PLTR",
    "CRWD",
    "DDOG",
    "ORCL",
    "CSCO",
    "HPQ",
    "DELL",
    "INTC",
    "AMD",
    "QCOM",
    "BTDR",
    "COIN",
    "SQ",
    "MARA",
    "V",
    "MA",
    "PYPL",
    "FISV",
    "PG",
    "EL",
    "COTY",
    "IFF",
]


# ---------------------------------------------------------
# 1. Cached Data Engine (XGBoost & Financials)
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_train_financial_model():
    """Pulls live financial statements, engineers features, and trains XGBoost."""
    records = []

    for ticker in PORTFOLIO_TICKERS:
        try:
            stock = yf.Ticker(ticker)
            financials = stock.financials.T
            balance_sheet = stock.balance_sheet.T

            if financials.empty or balance_sheet.empty:
                continue

            merged = financials.join(
                balance_sheet, how="inner", lsuffix="_inc", rsuffix="_bal"
            )
            merged = merged.reset_index().rename(columns={"index": "Fiscal Year"})

            # Correction Ledger applied: Maintain a single consolidated data column
            merged["Fiscal Year"] = pd.to_datetime(merged["Fiscal Year"])
            merged["Company"] = ticker

            for _, row in merged.iterrows():
                rev = row.get("Total Revenue") or row.get("Operating Revenue") or np.nan
                ni = (
                    row.get("Net Income")
                    or row.get("Net Income Common Stockholders")
                    or np.nan
                )
                assets = row.get("Total Assets") or np.nan
                liab = (
                    row.get("Total Liabilities Net Minority Interest")
                    or row.get("Total Liabilities")
                    or np.nan
                )

                if pd.notna(rev) and pd.notna(ni):
                    records.append(
                        {
                            "Company": ticker,
                            "Fiscal Year": row["Fiscal Year"],
                            "Total Revenue": float(rev),
                            "Net Income": float(ni),
                            "Total Assets": (
                                float(assets) if pd.notna(assets) else float(rev) * 1.5
                            ),
                            "Total Liabilities": (
                                float(liab) if pd.notna(liab) else float(rev) * 0.8
                            ),
                        }
                    )
        except Exception:
            pass

    master_df = pd.DataFrame(records).dropna()
    master_df = master_df.sort_values(by=["Company", "Fiscal Year"])

    feature_rows = []
    for comp, group in master_df.groupby("Company"):
        group = group.copy()
        group["Net_Margin"] = group["Net Income"] / group["Total Revenue"]
        group["Debt_Ratio"] = group["Total Liabilities"] / group["Total Assets"]
        group["Revenue_Growth_YoY"] = group["Total Revenue"].pct_change()
        group["Target_Revenue"] = group["Total Revenue"].shift(-1)
        feature_rows.append(group)

    # Update master_df to permanently include the new engineered columns
    master_df = pd.concat(feature_rows, ignore_index=True)

    # Create the clean training dataset by dropping rows with NaN target values
    train_df = master_df.dropna()

    feature_cols = [
        "Total Revenue",
        "Net Income",
        "Net_Margin",
        "Debt_Ratio",
        "Revenue_Growth_YoY",
    ]
    X = train_df[feature_cols]
    y = train_df["Target_Revenue"]

    model = xgb.XGBRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42
    )
    model.fit(X, y)

    return master_df, model, feature_cols


# ---------------------------------------------------------
# 2. Cached Vector Database Engine
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def initialize_vector_database():
    """Handles incremental 10-K downloading, batching, and ChromaDB embeddings."""
    db_path = os.path.join(script_dir, "chroma_db_master")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory=db_path, embedding_function=embeddings)

    existing_data = vectorstore.get()
    existing_sources = {
        meta.get("source") for meta in existing_data.get("metadatas", []) if meta
    }
    missing_tickers = [
        t for t in PORTFOLIO_TICKERS if f"SEC_{t}_10-K" not in existing_sources
    ]

    if missing_tickers:
        new_docs = []
        for ticker in missing_tickers:
            try:
                company = Company(ticker)
                filings = company.get_filings(form="10-K")
                if filings:
                    new_docs.append(
                        Document(
                            page_content=filings[0].text(),
                            metadata={"source": f"SEC_{ticker}_10-K"},
                        )
                    )
            except Exception:
                pass

        if new_docs:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=600, chunk_overlap=80
            )
            new_chunks = text_splitter.split_documents(new_docs)

            # Batched processing to bypass SQLite parameter limits
            batch_size = 4000
            for i in range(0, len(new_chunks), batch_size):
                vectorstore.add_documents(new_chunks[i : i + batch_size])

    return vectorstore


# ---------------------------------------------------------
# 3. Application Initialization & Tool Bindings
# ---------------------------------------------------------
with st.spinner(
    "Initializing Datasets, Vector Stores, and Machine Learning Models... (This may take a minute on first run)"
):
    master_df, xgb_model, feature_cols = load_and_train_financial_model()
    vectorstore = initialize_vector_database()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 25})


@tool
def get_financial_metric(company: str, year: int, metric: str) -> str:
    """Look up historical financial data (Total Revenue, Net Income, Total Assets, Total Liabilities)."""
    try:
        filtered = master_df[
            (master_df["Company"].str.upper() == company.upper())
            & (master_df["Fiscal Year"].dt.year == year)
        ]
        if filtered.empty:
            return f"No records found for {company} in {year}."
        val = filtered.iloc[0].get(metric, "Metric not found")
        return f"{company}'s {metric} in {year} was ${val:,.0f}."
    except Exception as e:
        return f"Error retrieving financial metric: {str(e)}"


@tool
def predict_revenue_xgboost(company: str) -> str:
    """Run the trained XGBoost model to forecast next fiscal year revenue based on historical momentum."""
    try:
        comp_df = master_df[
            master_df["Company"].str.upper() == company.upper()
        ].sort_values("Fiscal Year")
        if len(comp_df) < 2:
            return (
                f"Insufficient historical depth to run XGBoost inference for {company}."
            )

        latest = comp_df.iloc[-1]
        prev = comp_df.iloc[-2]

        net_margin = latest["Net Income"] / latest["Total Revenue"]
        debt_ratio = latest["Total Liabilities"] / latest["Total Assets"]
        rev_growth = (latest["Total Revenue"] - prev["Total Revenue"]) / prev[
            "Total Revenue"
        ]

        input_data = pd.DataFrame(
            [
                {
                    "Total Revenue": latest["Total Revenue"],
                    "Net Income": latest["Net Income"],
                    "Net_Margin": net_margin,
                    "Debt_Ratio": debt_ratio,
                    "Revenue_Growth_YoY": rev_growth,
                }
            ]
        )[feature_cols]

        prediction = xgb_model.predict(input_data)[0]
        return (
            f"XGBoost Model Forecast for {company}:\n"
            f"- Most Recent Actual Revenue ({latest['Fiscal Year'].year}): ${latest['Total Revenue']:,.0f}\n"
            f"- Forecasted Next-Period Revenue: ${prediction:,.0f}\n"
            f"- Implied Model Growth: {((prediction - latest['Total Revenue']) / latest['Total Revenue']) * 100:.2f}%"
        )
    except Exception as e:
        return f"XGBoost inference error: {str(e)}"


rag_tool = create_retriever_tool(
    retriever,
    name="SEC_Policy_RAG",
    description="Search unstructured 10-K filings to find supply chain, geopolitical, and cloud infrastructure risk disclosures.",
)


@tool
def search_live_web(query: str) -> str:
    """Search the live web for real-time news, materializing risks, and market developments."""
    try:
        response = tavily_client.search(query=query)
        return "\n".join(
            [
                f"- {r['title']}: {r['content']} (Source: {r['url']})"
                for r in response.get("results", [])[:4]
            ]
        )
    except Exception as e:
        return f"Web search error: {str(e)}"


tools = [get_financial_metric, predict_revenue_xgboost, rag_tool, search_live_web]

# ---------------------------------------------------------
# 4. Dashboard UI
# ---------------------------------------------------------
st.sidebar.title("Execution Parameters")
st.sidebar.markdown(
    "Configure the agent workflow for automated enterprise risk intelligence."
)

selected_entities = st.sidebar.multiselect(
    "Target Entities", PORTFOLIO_TICKERS, default=["XYZ", "NVDA"]
)
workflow_type = st.sidebar.radio(
    "Workflow Protocol", ["Comparative Threat Matrix", "Single Entity Deep Dive"]
)

st.title("Automated Risk Intelligence Engine")
st.markdown(
    "Synthesizing quantitative ML forecasts, SEC structured policy, and live market dynamics."
)

if st.button("Execute Intelligence Workflow", type="primary"):
    if not selected_entities:
        st.warning("Please select at least one entity from the sidebar.")
    else:
        llm = ChatOpenAI(
            model="gpt-5.6-luna",
            temperature=0.5,
            model_kwargs={"reasoning_effort": "none"},
        )
        agent_executor = create_agent(model=llm, tools=tools)

        system_instruction = """
        You are a Lead Risk Services AI Analyst.
        MANDATORY AUDIT RULE: Every quantitative claim, forecast, historical metric, and risk factor you output MUST be immediately followed by an inline citation bracket detailing the exact tool used.
        Example: 'Forecasted revenue is $410B [Source: predict_revenue_xgboost] while Taiwan wafer concentration remains a primary bottleneck [Source: SEC_Policy_RAG, SEC_NVDA_10-K].'
        """

        entities_str = ", ".join(selected_entities)

        if workflow_type == "Comparative Threat Matrix":
            user_query = (
                f"Execute a comprehensive Risk & Forecast Audit on {entities_str}:\n"
                "1. Run predict_revenue_xgboost on the companies to get their quantitative baseline projections.\n"
                "2. Query SEC_Policy_RAG for their top stated supply chain, data center, or hardware risks in their 10-Ks.\n"
                "3. Use search_live_web to verify if any semiconductor shortages, memory pricing shifts, or network security threats have materialized recently.\n"
                "4. Synthesize everything into an audited comparative report highlighting shared vulnerabilities."
            )
        else:
            user_query = (
                f"Execute a deep-dive analysis on {entities_str}:\n"
                "1. Extract their historical financial metrics and run predict_revenue_xgboost.\n"
                "2. Query SEC_Policy_RAG to summarize their core operational vulnerabilities.\n"
                "3. Synthesize the findings into an audited single-entity report."
            )

        with st.spinner(f"Agent orchestrating toolchain for {entities_str}..."):
            response = agent_executor.invoke(
                {
                    "messages": [
                        SystemMessage(content=system_instruction),
                        ("user", user_query),
                    ]
                }
            )

        st.markdown("---")
        st.subheader("Final Audited Risk & Forecast Report")
        st.write(response["messages"][-1].content)

        st.markdown("---")
        st.subheader("Quantitative Projections Data (Live XGBoost Engine)")

        # Displaying the underlying Dataframe for transparency
        filtered_df = master_df[master_df["Company"].isin(selected_entities)].copy()

        # Formatting for display
        filtered_df["Fiscal Year"] = filtered_df["Fiscal Year"].dt.strftime("%Y")
        st.dataframe(
            filtered_df[
                [
                    "Company",
                    "Fiscal Year",
                    "Total Revenue",
                    "Net Income",
                    "Net_Margin",
                    "Revenue_Growth_YoY",
                ]
            ].style.format(
                {
                    "Total Revenue": "${:,.0f}",
                    "Net Income": "${:,.0f}",
                    "Net_Margin": "{:.2%}",
                    "Revenue_Growth_YoY": "{:.2%}",
                }
            ),
            use_container_width=True,
        )
