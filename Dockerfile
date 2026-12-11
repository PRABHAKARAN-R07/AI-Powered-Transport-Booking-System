FROM python:3.12-slim

WORKDIR /app

# Create non-root user expected by Hugging Face Spaces
RUN useradd -m -u 1000 user

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY documents ./documents
COPY .env.example ./.env.example

RUN mkdir -p /app/data /home/user/.cache && chown -R user:user /app /home/user

USER user
ENV HOME=/home/user
ENV PATH="/home/user/.local/bin:${PATH}"
ENV PORT=7860

# Pre-ingest company documents and cache ONNX MiniLM-L6-v2 embeddings during build
RUN python -c "from app.rag.ingest import ingest_documents; from app.tools.pricing import sync_rate_cards_to_db; print(ingest_documents(reset=True)); sync_rate_cards_to_db()"

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
