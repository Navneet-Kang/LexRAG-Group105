# LexRAG | Group 105
NLP Application Course — Legal & Compliance. A local, page-aware naive RAG application for Canadian private-sector privacy compliance guidance; not legal advice.

## Quick start (Python 3.11 or 3.12)
1. Extract the ZIP and open a terminal in this project folder.
2. Install Tesseract OCR and ensure `tesseract --version` works.
   - Windows: install Tesseract and add its installation folder to PATH.
   - macOS: `brew install tesseract`
   - Debian/Ubuntu: `sudo apt install tesseract-ocr`
3. Create environment: `python -m venv .venv`. Activate: Windows PowerShell `.venv\Scripts\Activate.ps1`; macOS/Linux `source .venv/bin/activate`.
4. Install: `python -m pip install -r requirements.txt`. First neural indexing downloads BGE-small model weights. Initial model load may take several minutes.
5. For the free compact LLM, run `python compact_llm.py` to download the pinned, checksummed FLAN-T5-small ONNX model (about 93 MiB). Optional: install Ollama from https://ollama.com and run `ollama pull llama3.2:3b` if a more capable generator is desired.
6. Launch: `python -m uvicorn app:app --host 127.0.0.1 --port 8000`. Open http://127.0.0.1:8000.
7. Choose chunking parameters and click "Index bundled dataset". For new documents, select multiple files and "Add selected files". Change configuration and index again to build/use that separate persistent index.
8. Choose FLAN-T5-small (free LLM) and ask a question, e.g. “How many tips are in the privacy policy tips fact sheet?” The model generates a short answer; the implementation accepts only normalized verbatim spans of a retrieved chunk and adds its citation. Choose Ollama LLM optionally. The offline evidence setting works even without Ollama; it displays exact source excerpts, not generative output. Inspect sources and export CSV/JSON using the session controls.

## Reproduce experiments
`python experiments/run.py` compares both strategies, two chunk sizes and k=3/5 over 12 manually specified question/evidence pairs, independently of the web server. Results are saved to experiments/summary.csv and details.json. The same BGE model is used across settings. Metrics are strict labeled span Hit@k, MRR and measured latency, not answer accuracy. Gold labels may miss alternate equally valid evidence and the tiny dataset is not a representative sample. Run with `LEXRAG_EMBEDDINGS=lsa` only if network/model download fails (PowerShell: `$env:LEXRAG_EMBEDDINGS="lsa"`); LSA is a distinct fallback and comparisons are not interchangeable.

## Dataset
Original OPC PDFs and JPG plus source-preserving converted TXT/short PDF. dataset/manifest.json records publisher, original URL, bytes, page count or dimensions and SHA-256. The 2008 self-assessment is historical guidance; the source set is not a current statutory authority. Don't use this for real compliance decisions. The separate demo_upload file is not part of the benchmark corpus.
To recreate missing files, install `lxml reportlab`, then run `python curate.py`. Delete only the files you wish to regenerate; the script preserves existing originals. Web content can change. Do not attribute material to the group that originated at the OPC.

## Design
- PDF parsing is per page, with OCR fallback for minimally textual pages; files are not split across page boundaries. Images use Tesseract, including upscale and sparse text mode; visual layouts may produce incorrect reading order.
- Fixed windows vs boundary-aware recursive-priority splitting: paragraph, new line, punctuation, whitespace. 1000 characters/100 overlap default, adjustable from 250–1400. Top-K 1–10.
- BGE-small English 384-dimensional normalized vectors; FAISS IndexFlatIP calculates exact cosine search. A persistent index and exact-chunk metadata are stored under state/ per configuration. Hashes prevent identical files from being inserted twice; uploads append vectors rather than rebuilding existing indexes.
- The Ollama prompt treats excerpts as evidence, demands source markers [S1] etc., and refuses insufficient context; citation ID validation is not full entailment verification.
- Export logs are browser-session-local and capture question, answer, mode, settings (JSON), latency, chunk IDs, scores and exact sources. No credentials are embedded.
- This single-user local prototype is not a production legal service. No access control, regulatory-version enforcement or prompt-injection proof. See Task B report.

### Optional small local LLM (no Ollama service)
Install `pip install ctransformers py-cpuinfo`. Download the education/demo GGUF model from https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF (file `tinyllama-1.1b-chat-v1.0.Q2_K.gguf`). Set `TINYLLAMA_MODEL` to its local absolute path, restart the server, select TinyLlama local LLM. It generates from the top retrieved passage only to fit the context; the output starts with its source marker. It is small and not reliable enough for legal advice. Prefer Ollama for stronger multi-source generation. Model weights are intentionally not bundled.

## Group 105
- Bhura Muhammed Ashraf Saidahemed
- Arathi K
- Bhuvan H S
- Navneet Kaur

The measured neural benchmark selects recursive 1000 characters, overlap 100, top-k 5 (75% strict span Hit@5). A fixed 500-character configuration achieved slightly higher MRR. The benchmark and captured browser sessions are included. The original corpus is six public OPC documents; the additional demo_upload example is a separate official limiting-collection article. Browser screenshots and API tests were recorded against the local running application; Ollama requires local user setup and has not been tested here.

### Actual generation test and limitation
The TinyLlama demonstration returned an erroneous count ("22 Tips") by confusing a page number with the fact-sheet title. This is preserved in the pre-guard screenshot and api_test.json as a documented failure, not a correct answer. The final TinyLlama implementation rejects a response unless it is a normalized exact quote in the top source. The guard was tested against that saved LLM output; the full model was not re-run after adding the guard. Ollama permits grounded paraphrasing with citation-ID validation but still requires human factual/entailment review.

## Deploying to Render (password-protected class demo)

This repository includes a Dockerfile and Render Blueprint (render.yaml). Do not put API keys, private documents, model weights or indexes into Git.

1. Make a private GitHub repository and upload the project files at its root.
2. In Render, connect the GitHub account, grant access to this repository, and choose New > Blueprint (or New > Web Service > Docker).
3. The blueprint declares the Free plan, a generated LEXRAG_ACCESS_PASSWORD and the lightweight LSA embedding backend. A free instance has limited RAM, CPU, and ephemeral storage, so indexing might be slow or exceed resource limits. For the BGE neural model used in the report, select a suitably sized higher-memory instance and set LEXRAG_EMBEDDINGS=neural (review pricing before enabling any paid instance).
4. Use the Render HTTPS URL. Browser login username: lexrag; password: generated LEXRAG_ACCESS_PASSWORD from the Render environment settings. Share only with authorized group members.
5. Index the bundled dataset. The upgraded free demo defaults to quantized FLAN-T5-small, a compact instruction-tuned generative model. The Docker build downloads pinned model weights and precomputes four LSA indexes (two strategies × two sizes), including the default, from the public corpus. Runtime starts without reprocessing the public documents. Exact evidence mode remains available. A separately hosted Ollama-compatible service may be configured by setting OLLAMA_BASE_URL, OLLAMA_MODEL and optionally OLLAMA_API_KEY in Render secrets. Selecting that engine sends retrieved passages and the question to that service; use only approved public documents. Never put credentials in the repository. TinyLlama requires local GGUF weights and is disabled in hosted mode.
6. Free instance files are ephemeral; uploaded documents may disappear after restart. The four bundled indexes are baked into the image and restored on a fresh deploy. Additional configurations use cached public document extraction. Do not upload personal or confidential data. A password gate is for a classroom demonstration only, not production access control; all authenticated users share the same index. Use the local neural mode for reproducing the reported benchmark.

Docker local test:
  docker build -t lexrag-group105 .
  docker run --rm -p 10000:10000 -e LEXRAG_EMBEDDINGS=lsa lexrag-group105
  open http://localhost:10000

See https://render.com/docs/blueprint-spec and https://render.com/docs/free.

### Free deployment LLM and security

FLAN-T5-small is an instruction-tuned encoder-decoder language model, using quantized ONNX weights from https://huggingface.co/Xenova/flan-t5-small (Apache 2.0; revision 311454e83bc784267fd7eef5940ee854144abbec). Greedy decoding is limited to 32 new tokens and uses up to three retrieved passages separately; an answer must be an exact normalized span and must contain wording beyond the question. The guard reduces unsupported content but does not prove answer relevance or legal correctness. ONNX sessions use one CPU thread. The database uses LSA on the Docker free demo and BGE on local default to reproduce benchmark results. Manual web service deployment without LEXRAG_HOSTED=1 remains public; set LEXRAG_HOSTED=1 and LEXRAG_ACCESS_PASSWORD in Render for private group access. Never upload confidential files.
