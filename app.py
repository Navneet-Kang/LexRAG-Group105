"""FastAPI backend. Run uvicorn app:app from this directory."""
import time, json, threading, uuid, os, base64, binascii, hmac
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rag import ROOT, DATA, STATE, Embedder, Store, answer

HOSTED=os.getenv('LEXRAG_HOSTED')=='1'
PASSWORD=os.getenv('LEXRAG_ACCESS_PASSWORD','')
if HOSTED and not PASSWORD:
    raise RuntimeError('Set LEXRAG_ACCESS_PASSWORD before hosting LexRAG')
app=FastAPI(title='LexRAG | Group 105',docs_url=None if HOSTED else '/docs',redoc_url=None if HOSTED else '/redoc',openapi_url=None if HOSTED else '/openapi.json')
@app.get('/health')
def health():
    return {'status':'ok','version':'2.0','embedding_backend':os.getenv('LEXRAG_EMBEDDINGS','neural')}
@app.middleware('http')
async def private_demo(request:Request, call_next):
    # A password gate protects the whole group demo, not separate tenant accounts.
    if HOSTED and request.url.path!='/health':
        try:
            scheme, credential=request.headers.get('authorization','').split(' ',1)
            user, pwd=base64.b64decode(credential,validate=True).decode('utf-8').split(':',1)
            valid=scheme.lower()=='basic' and hmac.compare_digest(user.encode(),b'lexrag') and hmac.compare_digest(pwd.encode(),PASSWORD.encode())
        except (ValueError,UnicodeError,binascii.Error):
            valid=False
        if not valid:
            return PlainTextResponse('Authentication required',status_code=401,headers={'WWW-Authenticate':'Basic realm="LexRAG Group105"', 'Cache-Control':'no-store'})
    response=await call_next(request)
    if HOSTED:
        response.headers['Cache-Control']='no-store'
    return response
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
lock=threading.RLock(); embedder=None
UPLOAD=STATE/'uploads'; UPLOAD.mkdir(exist_ok=True)
def model():
    global embedder
    if embedder is None: embedder=Embedder()
    return embedder
def store(strategy,size,overlap):
    if strategy not in ('fixed','recursive') or not 250<=size<=1400 or not 0<=overlap<min(size,300):
        raise HTTPException(400,'Invalid chunk settings')
    return Store(model(),strategy,size,overlap)
def ingest(s, paths):
    errors=[]; added=0
    for p in paths:
        try: added+=s.add(p.name,p.read_bytes())
        except Exception as e: errors.append(f'{p.name}: {e}')
    return dict(added=added,total=len(s.rows),files=len({r['sha256'] for r in s.rows}),errors=errors,embedding=s.embedder.name)
@app.get('/')
def home():return FileResponse(ROOT/'static'/'index.html')
@app.post('/api/seed')
def seed(strategy:str=Form('recursive'),size:int=Form(1000),overlap:int=Form(100)):
    with lock:
        s=store(strategy,size,overlap)
        return ingest(s,[p for p in sorted(DATA.iterdir()) if p.suffix.lower() in ('.pdf','.txt','.jpg','.jpeg','.png')] + sorted(p for p in UPLOAD.glob('*/*') if p.is_file()))
@app.post('/api/upload')
async def upload(files:list[UploadFile]=File(...),strategy:str=Form(...),size:int=Form(...),overlap:int=Form(...)):
    paths=[]
    for f in files:
        name=Path(f.filename or '').name
        if Path(name).suffix.lower() not in ('.pdf','.txt','.jpg','.jpeg','.png'):raise HTTPException(400,'Unsupported file')
        b=await f.read(25*1024*1024+1)
        if len(b)>25*1024*1024: raise HTTPException(413,'File exceeds 25 MB')
        import hashlib
        # Preserve filename; use content hash subdirectory for collision isolation.
        p=UPLOAD/hashlib.sha256(b).hexdigest()
        p.mkdir(exist_ok=True); p=p/name; p.write_bytes(b); paths.append(p)
    with lock:return ingest(store(strategy,size,overlap),paths)
class Query(BaseModel):
    question:str=Field(min_length=1,max_length=1000)
    strategy:str='recursive'
    size:int=1000
    overlap:int=100
    k:int=Field(default=5,ge=1,le=10)
    engine:str='flan'
@app.post('/api/query')
def query(q:Query):
    if q.engine not in ('evidence','ollama','tinyllama','flan'):raise HTTPException(400,'Invalid answer mode')
    if HOSTED and q.engine=='tinyllama':raise HTTPException(400,'TinyLlama is local-only in hosted mode')
    if HOSTED and q.engine=='ollama' and not os.getenv('OLLAMA_BASE_URL'):raise HTTPException(503,'Hosted Ollama server is not configured. Use offline evidence mode.')
    t=time.perf_counter()
    with lock:
        s=store(q.strategy,q.size,q.overlap)
        found=s.search(q.question,q.k)
    retrieval=round((time.perf_counter()-t)*1000,2)
    try: response,mode=answer(q.question,found,q.engine)
    except Exception as e:raise HTTPException(503,f'LLM unavailable: {e}. Install the selected model or choose evidence mode.')
    record=dict(query_id=str(uuid.uuid4()),question=q.question,answer=response,mode=mode,embedding=s.embedder.name,settings=q.model_dump(),retrieval_ms=retrieval,total_ms=round((time.perf_counter()-t)*1000,2),sources=found)
    return record
