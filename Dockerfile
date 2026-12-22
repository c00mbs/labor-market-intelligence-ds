FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home appuser
USER appuser
ENTRYPOINT ["python", "-m", "lmi.cli"]
CMD ["eval", "--n", "1200", "--seed", "42"]
