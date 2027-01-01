#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
go test -race -v ./...
go build -trimpath -ldflags="-s -w" -o ./spark-music-studio .
ls -lh ./spark-music-studio
