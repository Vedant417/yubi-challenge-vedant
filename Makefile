IMAGE := bondengine:latest

.PHONY: build run test serve bench lint

build:
	docker build -t $(IMAGE) .

run: build
	docker run --rm $(IMAGE)

test: build
	docker run --rm $(IMAGE) python -m pytest

serve: build
	docker run --rm -p 8000:8000 $(IMAGE) bondengine serve --host 0.0.0.0

bench: build
	docker run --rm $(IMAGE) bondengine bench

lint:
	ruff check src tests
