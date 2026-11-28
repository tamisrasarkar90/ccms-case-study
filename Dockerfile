FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ccms ./ccms
COPY model ./model
COPY static ./static
COPY app.py .
RUN useradd -m -u 1000 user
USER user
EXPOSE 7860
# Hugging Face Spaces uses 7860; Render/Railway/Fly pass $PORT
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 2"]
