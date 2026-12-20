"""Run with `pip install httpx` and `python tests/hosted_smoke.py`."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(LEXRAG_HOSTED='1',LEXRAG_ACCESS_PASSWORD='local-test-only',
                      LEXRAG_EMBEDDINGS='lsa',LEXRAG_STATE=tmp)
    os.environ.pop('OLLAMA_BASE_URL',None)
    from app import app
    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        assert c.get('/health').status_code==200
        assert c.get('/').status_code==401
        assert c.post('/api/query',json={'question':'What is consent?'}).status_code==401
        assert c.get('/',auth=('lexrag','wrong')).status_code==401
        assert c.get('/',auth=('lexrag','local-test-only')).status_code==200
        assert c.get('/static/style.css',auth=('lexrag','local-test-only')).status_code==200
        assert c.post('/api/query',auth=('lexrag','local-test-only'),json={'question':'what is consent?','engine':'ollama'}).status_code==503
        print('PASS: health, authentication, static UI, unavailable hosted LLM')
