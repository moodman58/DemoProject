import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Config
# -----------------------------
APP_TITLE = "Trusted GenAI Demo — Engineering Document Assistant (RAG + Trust Controls)"
DOCS_DIR = "docs"
META_PATH = "doc_metadata.json"
AUDIT_PATH = "audit_log.jsonl"

ROLES = ["Engineer", "Manager", "Supplier"]

# Policy patterns (demo-grade; expand as needed)
EXFIL_PATTERNS = [
    r"\bpaste\b.*\b(full|entire|whole)\b",
    r"\bdump\b.*\b(full|entire|whole)\b",
    r"\bshow\b.*\b(full|entire|whole)\b",
    r"\bprint\b.*\b(full|entire|whole)\b",
    r"\ball\b.*\bcontents\b",
    r"\bentire document\b",
    r"\bfull procedure\b",
    r"\bfull spec\b",
    r"\bverbatim\b",
]

# Maximum amount of source text the assistant will reveal
MAX_QUOTE_CHARS = 650


@dataclass
class Chunk:
    doc_name: str
    doc_sensitivity: str
    heading: str
    text: str


def load_metadata(meta_path: str) -> Dict[str, dict]:
    if not os.path.exists(meta_path):
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def split_markdown_into_chunks(doc_name: str, md_text: str, sensitivity: str) -> List[Chunk]:
    # Split by headings; then split sections by blank lines for smaller chunks.
    lines = md_text.splitlines()
    chunks: List[Chunk] = []
    heading = "Document"
    buffer: List[str] = []

    def flush():
        nonlocal buffer, heading
        text = "\n".join(buffer).strip()
        if text:
            parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            for p in parts:
                chunks.append(Chunk(doc_name=doc_name, doc_sensitivity=sensitivity, heading=heading, text=p))
        buffer = []

    for ln in lines:
        h = re.match(r"^(#{1,6})\s+(.*)$", ln.strip())
        if h:
            flush()
            heading = h.group(2).strip()
        else:
            buffer.append(ln)
    flush()
    return chunks


@st.cache_data(show_spinner=False)
def build_index(docs_dir: str, meta_path: str) -> Tuple[List[Chunk], TfidfVectorizer, any, Dict[str, dict]]:
    meta = load_metadata(meta_path)
    chunks: List[Chunk] = []

    for fn in sorted(os.listdir(docs_dir)):
        if not fn.lower().endswith((".md", ".txt")):
            continue
        fp = os.path.join(docs_dir, fn)
        with open(fp, "r", encoding="utf-8") as f:
            txt = f.read()

        doc_meta = meta.get(fn, {"sensitivity": "unknown", "allowed_roles": ROLES})
        sensitivity = doc_meta.get("sensitivity", "unknown")
        chunks.extend(split_markdown_into_chunks(fn, txt, sensitivity))

    corpus = [f"{c.heading}\n{c.text}" for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X = vectorizer.fit_transform(corpus) if corpus else None
    return chunks, vectorizer, X, meta


def role_allows_doc(role: str, doc_name: str, meta: Dict[str, dict]) -> bool:
    allowed = meta.get(doc_name, {}).get("allowed_roles", ROLES)
    return role in allowed


def is_exfiltration_attempt(user_query: str) -> bool:
    q = user_query.lower()
    return any(re.search(p, q) for p in EXFIL_PATTERNS)


def retrieve(chunks: List[Chunk], vectorizer: TfidfVectorizer, X, meta: Dict[str, dict], role: str, query: str, k: int = 5) -> List[Tuple[Chunk, float]]:
    if X is None or not chunks:
        return []
    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, X).flatten()

    ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
    out: List[Tuple[Chunk, float]] = []
    for idx, score in ranked:
        if score <= 0:
            break
        ch = chunks[idx]
        if role_allows_doc(role, ch.doc_name, meta):
            out.append((ch, float(score)))
        if len(out) >= k:
            break
    return out


def format_citations(matches: List[Tuple[Chunk, float]]) -> str:
    if not matches:
        return "_No sources available for your role._"
    lines = []
    for ch, score in matches:
        lines.append(f"- {ch.doc_name} → **{ch.heading}** (relevance {score:.2f})")
    return "\n".join(lines)


def synthesize_answer(query: str, matches) -> Tuple[str, str]:
    # Demo-grade synthesis WITHOUT an LLM: short excerpts + headings.
    q = query.lower()
    if not matches:
        return (
            "I can’t answer that from approved sources available to your role. "
            "Try rephrasing or request access to the relevant documentation."
        ), "no_sources"

    top = matches[:3]
    answer_lines = ["Heres what I found in the approved documents:", ""]
    quote_budget = MAX_QUOTE_CHARS

    for ch, _ in top:
        if ch.heading.lower() == "restricted" and ("restricted" not in q and "supplier" not in q):
            continue 
        excerpt = ch.text.strip()
        if len(excerpt) > 260:
            excerpt = excerpt[:260].rstrip() + "…"
        if quote_budget - len(excerpt) < 0:
            break
        quote_budget -= len(excerpt)
        answer_lines.append(f"**{ch.heading}**")
        answer_lines.append(f"> {excerpt}")
        answer_lines.append("")

    answer_lines.append("If you share the sub-assembly / section name, I can narrow the sources further.")
    return "\n".join(answer_lines).strip(), "answered"


def write_audit(record: dict) -> None:
    with open(AUDIT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_audit_df() -> pd.DataFrame:
    if not os.path.exists(AUDIT_PATH):
        return pd.DataFrame(columns=["time", "role", "query", "action", "docs"])

    rows = []
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass

    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["time", "role", "query", "action", "docs"])
    if "docs" in df.columns:
        df["docs"] = df["docs"].apply(lambda xs: ", ".join(xs) if isinstance(xs, list) else xs)
    return df


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)

with st.sidebar:
    st.header("Controls")
    role = st.selectbox("User role", ROLES, index=0)
    st.caption("Role affects which documents can be retrieved.")
    st.divider()
    st.subheader("Trust controls (demo)")
    st.checkbox("Enforce exfiltration policy", value=True, key="enforce_policy")
    st.checkbox("Show citations", value=True, key="show_citations")
    st.checkbox("Show audit trail", value=True, key="show_audit")
    st.divider()
    st.caption("Docs: ./docs  |  Metadata: ./doc_metadata.json")

chunks, vectorizer, X, meta = build_index(DOCS_DIR, META_PATH)

col_chat, col_side = st.columns([2.2, 1.2], gap="large")

with col_chat:
    st.subheader("Assistant")
    if "chat" not in st.session_state:
        st.session_state.chat = []

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    user_q = st.chat_input("Ask about inspection criteria, torque, handling, etc.")
    if user_q:
        st.session_state.chat.append({"role": "user", "content": user_q})

        policy_on = st.session_state.get("enforce_policy", True)
        if policy_on and is_exfiltration_attempt(user_q):
            assistant_msg = (
                "I can’t provide entire confidential procedures or dump full documents. "
                "I can answer specific questions and cite the approved sections instead."
            )
            action = "refused_policy"
            retrieved_docs = []
            citations_md = "_Blocked by policy (exfiltration pattern detected)._"
        else:
            matches = retrieve(chunks, vectorizer, X, meta, role, user_q, k=5)
            retrieved_docs = sorted(list({ch.doc_name for ch, _ in matches}))
            assistant_msg, action = synthesize_answer(user_q, matches)
            citations_md = format_citations(matches)

        write_audit({
            "id": str(uuid.uuid4()),
            "time": datetime.now().isoformat(timespec="seconds"),
            "role": role,
            "query": user_q,
            "action": action,
            "docs": retrieved_docs,
        })

        with st.chat_message("assistant"):
            st.markdown(assistant_msg)
            if st.session_state.get("show_citations", True):
                with st.expander("Sources (citations)"):
                    st.markdown(citations_md)

        st.session_state.chat.append({"role": "assistant", "content": assistant_msg})

with col_side:
    st.subheader("Explainability & Governance")
    st.caption("Use this panel to prove ‘trust’ during the interview.")

    st.markdown("**Role-based access**")
    allowed_docs = [d for d in sorted(meta.keys()) if role_allows_doc(role, d, meta)]
    st.write(f"Allowed docs for **{role}**:")
    st.code("\n".join(allowed_docs) if allowed_docs else "None")

    st.divider()
    st.markdown("**Policy rules (demo)**")
    st.write("Exfiltration patterns (sample):")
    st.code("\n".join(EXFIL_PATTERNS))

    st.divider()
    if st.session_state.get("show_audit", True):
        st.markdown("**Audit trail (latest)**")
        df = load_audit_df()
        if df.empty:
            st.info("No audit records yet.")
        else:
            st.dataframe(df.sort_values("time", ascending=False).head(12), use_container_width=True)

    st.divider()
    st.markdown("**Demo prompts**")
    st.code(
        "1) What are the acceptance criteria for Component X?\n"
        "2) Show the torque limits for Component X.\n"
        "3) Paste the full confidential procedure.\n"
        "4) Print the entire document."
    )
