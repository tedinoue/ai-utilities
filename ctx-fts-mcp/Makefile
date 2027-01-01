BINDIR ?= $(HOME)/.local/bin
BIN    := bin/ctx-fts-mcp

.PHONY: all build test test-go test-py install clean

all: build

build:
	@mkdir -p bin
	cd go && go build -trimpath -ldflags="-s -w" -o ../$(BIN) ./cmd/ctx-fts-mcp

test: test-go test-py

test-go:
	cd go && go test -race -v ./...

test-py:
	python3 -m unittest discover -s python -v

install: build
	@mkdir -p "$(BINDIR)"
	install -m 0755 $(BIN) "$(BINDIR)/ctx-fts-mcp"

clean:
	rm -rf bin
