IMAGE := bondengine:latest

.PHONY: build run test test-docker lint

build:
	docker build -t $(IMAGE) .

run: build
	docker run --rm $(IMAGE)

test:
	python -m pytest

test-docker: build
	docker run --rm $(IMAGE) python -m pytest

lint:
	ruff check src tests