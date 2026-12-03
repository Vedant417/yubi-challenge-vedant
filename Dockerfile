FROM python:3.13.7-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.lock ./
RUN pip install -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .

COPY tests ./tests
COPY data ./data

RUN useradd --create-home --uid 10001 engine && chown -R engine /app
USER engine

EXPOSE 8000
CMD ["bondengine", "demo"]