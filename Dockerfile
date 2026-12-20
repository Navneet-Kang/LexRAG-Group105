FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LEXRAG_EMBEDDINGS=lsa LEXRAG_LLM_DIR=/app/flan_model
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py rag.py curate.py compact_llm.py build_demo.py /app/
COPY static /app/static
COPY dataset /app/dataset
RUN python compact_llm.py && python build_demo.py
RUN useradd --create-home lexrag && mkdir -p /app/state && chown -R lexrag:lexrag /app
USER lexrag
EXPOSE 10000
CMD ["sh","-c","exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
