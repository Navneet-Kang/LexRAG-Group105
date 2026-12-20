"""Run after python compact_llm.py and LEXRAG_EMBEDDINGS=lsa python build_demo.py.
Requires httpx. Uses the caller's prepared demo index without modifying it.
"""
from pathlib import Path
import sys
import os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("LEXRAG_EMBEDDINGS","lsa")
from app import app
from fastapi.testclient import TestClient

with TestClient(app) as c:
    assert c.get("/health").status_code == 200
    assert c.get("/").status_code == 200
    result = c.post("/api/query",json={
        "question":"How many tips are in the privacy policy tips fact sheet?",
        "engine":"flan", "strategy":"recursive", "size":1000, "overlap":100, "k":5,
    })
    result.raise_for_status()
    d=result.json()
    assert d["answer"] == "10 [S1]", d["answer"]
    assert d["sources"][0]["filename"] == "privacy_policy_tips.pdf"
    assert d["sources"][0]["reference"] == "Page 1"
    assert d["mode"].startswith("FLAN-T5")
    print("PASS", d["answer"], d["mode"], d["total_ms"], "ms")
