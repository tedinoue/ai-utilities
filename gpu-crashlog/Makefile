BINDIR ?= /usr/local/bin
BIN    := gpu-crashlog

.PHONY: all build test install clean

all: build

build:
	go build -trimpath -ldflags="-s -w" -o $(BIN) .

test:
	go test -count=1 -race -v ./...

install: build
	install -d "$(DESTDIR)$(BINDIR)"
	install -m 0755 $(BIN) "$(DESTDIR)$(BINDIR)/$(BIN)"

clean:
	rm -f $(BIN)
