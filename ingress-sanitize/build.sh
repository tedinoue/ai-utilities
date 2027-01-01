#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-$HOME/.local/bin/ingress-sanitize}"
mkdir -p "$(dirname "$OUT")"
go test -race -v ./...
go build -trimpath -o "$OUT" .
echo "Built $OUT ($(du -h "$OUT" | cut -f1))"
