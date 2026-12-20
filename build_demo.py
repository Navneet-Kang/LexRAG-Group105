"""Prepare the bundled public corpus and all benchmark LSA indexes during image build."""
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('LEXRAG_EMBEDDINGS','lsa')
from rag import DATA, STATE, Embedder, Store, parse
cache=STATE/'parsed'
cache.mkdir(parents=True,exist_ok=True)
files=[p for p in sorted(DATA.iterdir()) if p.suffix.lower() in ('.pdf','.txt','.png','.jpg','.jpeg')]
for p in files:
    raw=p.read_bytes()
    out=cache/(hashlib.sha256(raw).hexdigest()+'.json')
    if not out.exists():
        out.write_text(json.dumps(list(parse(p.name,raw)),ensure_ascii=False))
e=Embedder()
for strategy in ('recursive','fixed'):
    for size,overlap in ((1000,100),(500,50)):
        store=Store(e,strategy,size,overlap)
        for p in files:
            store.add(p.name,p.read_bytes())
        print(strategy,size,overlap,len(store.rows),flush=True)
