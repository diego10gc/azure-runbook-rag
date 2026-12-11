FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY corpus ./corpus
# Build the index at image build time (downloads the embedding model once).
RUN python -m runbook_rag.ingest corpus --out index
ENV RAG_INDEX_DIR=/app/index
EXPOSE 8000
# Pass ANTHROPIC_API_KEY at runtime: docker run -e ANTHROPIC_API_KEY=... -p 8000:8000 azure-runbook-rag
CMD ["uvicorn", "runbook_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
