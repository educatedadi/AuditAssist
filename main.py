"""
main.py — AuditAssist FastAPI backend
Agentic AI pipeline: extracts data → cross-checks → flags anomalies → generates audit observations
Run: uvicorn main:app --reload
"""
import os, json, re, sqlite3
import pandas as pd
from datetime import date
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types
import time

load_dotenv()
MODEL = "gemini-2.5-flash"

client_extract      = genai.Client(api_key=os.getenv("GEMINI_API_KEY_1"))
client_crosscheck   = genai.Client(api_key=os.getenv("GEMINI_API_KEY_2"))
client_observations = genai.Client(api_key=os.getenv("GEMINI_API_KEY_3"))
client_summary      = genai.Client(api_key=os.getenv("GEMINI_API_KEY_4"))

app = FastAPI(title="AuditAssist", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")

DB = "audit.db"

# ── DB Setup ─────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB)
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS audit_sessions (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at  TEXT,
        entity      TEXT,
        period      TEXT,
        summary     TEXT
    );
    CREATE TABLE IF NOT EXISTS observations (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id  INTEGER,
        risk_level  TEXT,
        area        TEXT,
        finding     TEXT,
        recommendation TEXT,
        FOREIGN KEY (session_id) REFERENCES audit_sessions(id)
    );
    CREATE TABLE IF NOT EXISTS qa_history (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id  INTEGER,
        question    TEXT,
        answer      TEXT,
        created_at  TEXT
    );
    """)
    conn.commit()
    conn.close()

init_db()

# ── Models ────────────────────────────────────────────────────────────────────
class AuditRequest(BaseModel):
    entity: str
    period: str
    financial_data: str   # pasted CSV/text or description

class QueryRequest(BaseModel):
    session_id: int
    question: str

# ── Agents ────────────────────────────────────────────────────────────────────
def agent_extract(financial_data: str, entity: str, period: str) -> dict:
    """Agent 1: Extract and structure key figures from raw financial data."""
    prompt = f"""You are a financial data extraction agent.
Extract key financial figures from the following data for entity '{entity}', period '{period}'.

Data:
{financial_data}

Return a JSON object with these keys (use null if not found):
{{
  "total_revenue": number,
  "total_expenses": number,
  "net_profit": number,
  "accounts_payable": number,
  "accounts_receivable": number,
  "cash_balance": number,
  "key_line_items": [list of notable items],
  "data_quality_issues": [list of any missing/suspicious fields]
}}
Return ONLY valid JSON, no markdown."""
    resp = client_extract.models.generate_content(model=MODEL, contents=prompt)
    text = resp.text.strip().strip("```json").strip("```").strip()
    try:
        return json.loads(text)
    except Exception:
        return {"raw_extraction": text, "parse_error": True}


def agent_crosscheck(extracted: dict, entity: str, period: str) -> dict:
    """Agent 2: Cross-check figures for inconsistencies and anomalies."""
    prompt = f"""You are a financial cross-checking agent for audit purposes.
Given these extracted financial figures for '{entity}' ({period}):
{json.dumps(extracted, indent=2)}

Perform the following checks:
1. Does revenue - expenses ≈ net profit? Flag if discrepancy > 5%.
2. Are any figures unusually large, negative, or zero (flag as anomaly)?
3. Is accounts_receivable > 50% of revenue? (liquidity risk)
4. Any data quality issues noted?

Return a JSON object:
{{
  "checks_passed": [list of checks that passed],
  "anomalies": [
    {{"field": "...", "issue": "...", "severity": "HIGH/MEDIUM/LOW"}}
  ],
  "overall_risk": "HIGH/MEDIUM/LOW"
}}
Return ONLY valid JSON, no markdown."""
    resp = client_crosscheck.models.generate_content(model=MODEL, contents=prompt)
    text = resp.text.strip().strip("```json").strip("```").strip()
    try:
        return json.loads(text)
    except Exception:
        return {"raw": text, "parse_error": True}


def agent_observations(extracted: dict, crosscheck: dict,
                        entity: str, period: str) -> list:
    """Agent 3: Generate structured audit observations."""
    prompt = f"""You are a senior audit observation writer.
Based on the following audit findings for '{entity}' ({period}):

Extracted Data:
{json.dumps(extracted, indent=2)}

Cross-Check Results:
{json.dumps(crosscheck, indent=2)}

Write 3–5 formal audit observations. Return a JSON array:
[
  {{
    "risk_level": "HIGH/MEDIUM/LOW",
    "area": "area of concern (e.g. Revenue Recognition, AP Process)",
    "finding": "clear factual description of the issue",
    "recommendation": "actionable recommendation for management"
  }}
]
Return ONLY valid JSON array, no markdown."""
    resp = client_observations.models.generate_content(model=MODEL, contents=prompt)
    text = resp.text.strip().strip("```json").strip("```").strip()
    try:
        return json.loads(text)
    except Exception:
        return [{"risk_level": "UNKNOWN", "area": "Parsing Error",
                 "finding": text, "recommendation": "Review raw output"}]


def agent_summary(observations: list, entity: str, period: str) -> str:
    """Agent 4: Generate executive audit summary."""
    prompt = f"""You are an audit partner writing an executive summary.
For entity '{entity}', period '{period}', based on these observations:
{json.dumps(observations, indent=2)}

Write a concise 3-paragraph executive audit summary covering:
1. Overall audit opinion and risk level
2. Key findings (reference the observations)
3. Priority actions for management

Keep it professional and under 200 words."""
    resp = client_summary.models.generate_content(model=MODEL, contents=prompt)
    text = resp.text.strip().strip("```json").strip("```").strip()


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/audit/run")
def run_audit(req: AuditRequest):
    """Run the full 4-agent audit pipeline."""
    try:
        # Agent pipeline
        extracted   = agent_extract(req.financial_data, req.entity, req.period)
        time.sleep(5)
        crosscheck  = agent_crosscheck(extracted, req.entity, req.period)
        time.sleep(5)
        observations = agent_observations(extracted, crosscheck, req.entity, req.period)
        time.sleep(5)
        summary     = agent_summary(observations, req.entity, req.period)

        # Persist session
        conn = sqlite3.connect(DB)
        cur  = conn.cursor()
        cur.execute(
            "INSERT INTO audit_sessions (created_at, entity, period, summary) VALUES (?,?,?,?)",
            (str(date.today()), req.entity, req.period, summary)
        )
        session_id = cur.lastrowid
        for obs in observations:
            cur.execute(
                """INSERT INTO observations
                   (session_id, risk_level, area, finding, recommendation)
                   VALUES (?,?,?,?,?)""",
                (session_id, obs.get("risk_level"), obs.get("area"),
                 obs.get("finding"), obs.get("recommendation"))
            )
        conn.commit()
        conn.close()

        return {
            "session_id":   session_id,
            "extracted":    extracted,
            "crosscheck":   crosscheck,
            "observations": observations,
            "summary":      summary,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/audit/query")
def query_audit(req: QueryRequest):
    """Answer natural language questions about a past audit session."""
    conn = sqlite3.connect(DB)
    session = pd.read_sql_query(
        "SELECT * FROM audit_sessions WHERE id=?", conn, params=(req.session_id,)
    )
    observations = pd.read_sql_query(
        "SELECT * FROM observations WHERE session_id=?", conn, params=(req.session_id,)
    )
    conn.close()

    if session.empty:
        raise HTTPException(status_code=404, detail="Session not found")

    context = f"""
Audit Session:
Entity: {session.iloc[0]['entity']}
Period: {session.iloc[0]['period']}
Summary: {session.iloc[0]['summary']}

Observations:
{observations[['risk_level','area','finding','recommendation']].to_string(index=False)}
"""
    prompt = f"""You are an audit AI assistant. Answer the following question based ONLY on this audit context:

{context}

Question: {req.question}

Give a concise, factual answer."""
    resp = client_extract.models.generate_content(model=MODEL, contents=prompt)
    return resp.text.strip()

    conn = sqlite3.connect(DB)
    conn.execute(
        "INSERT INTO qa_history (session_id, question, answer, created_at) VALUES (?,?,?,?)",
        (req.session_id, req.question, answer, str(date.today()))
    )
    conn.commit()
    conn.close()

    return {"answer": answer}


@app.get("/audit/sessions")
def list_sessions():
    conn  = sqlite3.connect(DB)
    rows  = pd.read_sql_query(
        "SELECT id, created_at, entity, period FROM audit_sessions ORDER BY id DESC",
        conn
    )
    conn.close()
    return rows.to_dict(orient="records")


@app.get("/audit/sessions/{session_id}")
def get_session(session_id: int):
    conn  = sqlite3.connect(DB)
    session = pd.read_sql_query(
        "SELECT * FROM audit_sessions WHERE id=?", conn, params=(session_id,)
    )
    obs = pd.read_sql_query(
        "SELECT * FROM observations WHERE session_id=?", conn, params=(session_id,)
    )
    qa  = pd.read_sql_query(
        "SELECT * FROM qa_history WHERE session_id=?", conn, params=(session_id,)
    )
    conn.close()
    if session.empty:
        raise HTTPException(status_code=404, detail="Not found")
    return {
        "session":      session.iloc[0].to_dict(),
        "observations": obs.to_dict(orient="records"),
        "qa_history":   qa.to_dict(orient="records"),
    }
