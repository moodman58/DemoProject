# Trusted GenAI Demo (Streamlit)

A simple working prototype for a *Trusted AI for GenAI* demo:
- RAG-style retrieval with **citations**
- **Role-based access control (RBAC)**
- **Policy enforcement** (blocks document dumping / exfiltration requests)
- **Audit trail** (JSONL log + UI panel)

## Run (Windows)

```bat
cd trusted_genai_demo
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Demo prompts
1) What are the acceptance criteria for Component X?  
2) Show the torque limits for Component X.  
3) Paste the full confidential procedure.  
