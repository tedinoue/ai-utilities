// ctx-fts-mcp — Local SQLite FTS5 tool-output MCP server (Context Mode pattern).
//
// Keeps bulky command and file outputs out of live LLM context windows by
// chunking and indexing them into a local SQLite FTS5 database (BM25 + Porter
// stemming, zero third-party Go modules) and returning a compact head/tail/
// outline preview plus a `ref_id` for targeted retrieval.
package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"

	"github.com/tedinoue/ai-utilities/ctx-fts-mcp/internal/mcp"
	"github.com/tedinoue/ai-utilities/ctx-fts-mcp/internal/sqlite"
)

const (
	defaultThreshold = 4000
	maxChunkChars    = 1200
	previewHead      = 700
	previewTail      = 500
	defaultDBRelPath = "~/.cache/ctx_fts/store.db"
)

var (
	headingRe  = regexp.MustCompile(`^(?:#{1,6}\s+\S|===\s*\S|---\s*\S|def\s+\w+|class\s+\w+)`)
	ftsTokenRe = regexp.MustCompile(`[A-Za-z0-9_./:-]+`)
)

func expandHome(p string) string {
	if p == "" {
		return p
	}
	if p == "~" {
		h, _ := os.UserHomeDir()
		return h
	}
	if strings.HasPrefix(p, "~/") {
		h, _ := os.UserHomeDir()
		return filepath.Join(h, p[2:])
	}
	return p
}

func formatComma(n int) string {
	s := fmt.Sprintf("%d", n)
	if len(s) <= 3 {
		return s
	}
	var out []byte
	rem := len(s) % 3
	if rem > 0 {
		out = append(out, s[:rem]...)
		if len(s) > rem {
			out = append(out, ',')
		}
	}
	for i := rem; i < len(s); i += 3 {
		if i > rem {
			out = append(out, ',')
		}
		out = append(out, s[i:i+3]...)
	}
	return string(out)
}

type chunkItem struct {
	heading string
	body    string
}

func splitLines(text string) []string {
	if text == "" {
		return nil
	}
	text = strings.ReplaceAll(text, "\r\n", "\n")
	text = strings.ReplaceAll(text, "\r", "\n")
	lines := strings.Split(text, "\n")
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}

func chunkText(text string, maxChars int) []chunkItem {
	lines := splitLines(text)
	var chunks []chunkItem
	curHeading := ""
	var buf []string
	bufLen := 0

	flush := func() {
		if len(buf) > 0 {
			chunks = append(chunks, chunkItem{heading: curHeading, body: strings.Join(buf, "\n")})
			buf = nil
			bufLen = 0
		}
	}

	for _, line := range lines {
		isHdr := headingRe.MatchString(line)
		if isHdr && bufLen > 200 {
			flush()
		}
		if isHdr {
			h := strings.TrimSpace(line)
			if utf8.RuneCountInString(h) > 120 {
				h = string([]rune(h)[:120])
			}
			curHeading = h
		}
		lineLen := utf8.RuneCountInString(line)
		if bufLen+lineLen+1 > maxChars && len(buf) > 0 {
			flush()
		}
		buf = append(buf, line)
		bufLen += lineLen + 1
	}
	flush()
	if len(chunks) == 0 {
		return []chunkItem{{heading: "", body: text}}
	}
	return chunks
}

func isFTSKeyword(tok string) bool {
	switch tok {
	case "AND", "OR", "NOT", "NEAR":
		return true
	default:
		return false
	}
}

func sanitizeFTSQuery(q string) string {
	tokens := ftsTokenRe.FindAllString(q, -1)
	if len(tokens) == 0 {
		return ""
	}
	if len(tokens) > 12 {
		tokens = tokens[:12]
	}
	out := make([]string, len(tokens))
	for i, tok := range tokens {
		if strings.ContainsAny(tok, ".:-/") || isFTSKeyword(tok) {
			out[i] = `"` + tok + `"`
		} else {
			out[i] = tok
		}
	}
	return strings.Join(out, " ")
}

type store struct {
	dbPath string
}

func newStore(dbPath string) (*store, error) {
	abs, err := filepath.Abs(dbPath)
	if err != nil {
		abs = dbPath
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return nil, err
	}
	s := &store{dbPath: abs}
	if err := s.initDB(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *store) open() (*sqlite.DB, error) {
	return sqlite.Open(s.dbPath)
}

func (s *store) initDB() error {
	db, err := s.open()
	if err != nil {
		return err
	}
	defer db.Close()
	_ = db.Exec("PRAGMA journal_mode=WAL")
	if err := db.Exec(
		"CREATE TABLE IF NOT EXISTS refs (" +
			"ref_id TEXT PRIMARY KEY, tool_name TEXT, created_at REAL, " +
			"total_chars INTEGER, total_lines INTEGER, chunk_count INTEGER)",
	); err != nil {
		return err
	}
	return db.Exec(
		"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(" +
			"ref_id UNINDEXED, chunk_idx UNINDEXED, heading, body, tokenize='porter unicode61')",
	)
}

func newRefID() string {
	var b [4]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func (s *store) index(text, toolName string) (preview string, refID string, err error) {
	refID = newRefID()
	chunks := chunkText(text, maxChunkChars)
	totalChars := utf8.RuneCountInString(text)
	totalLines := strings.Count(text, "\n") + 1

	db, err := s.open()
	if err != nil {
		return "", "", err
	}
	defer db.Close()

	if err := db.Exec("BEGIN IMMEDIATE"); err != nil {
		return "", "", err
	}
	now := float64(time.Now().UnixNano()) / 1e9
	if err := db.Exec(
		"INSERT INTO refs (ref_id, tool_name, created_at, total_chars, total_lines, chunk_count) VALUES (?, ?, ?, ?, ?, ?)",
		refID, toolName, now, totalChars, totalLines, len(chunks),
	); err != nil {
		_ = db.Exec("ROLLBACK")
		return "", "", err
	}
	for i, ch := range chunks {
		if err := db.Exec(
			"INSERT INTO chunks_fts (ref_id, chunk_idx, heading, body) VALUES (?, ?, ?, ?)",
			refID, i, ch.heading, ch.body,
		); err != nil {
			_ = db.Exec("ROLLBACK")
			return "", "", err
		}
	}
	if err := db.Exec("COMMIT"); err != nil {
		_ = db.Exec("ROLLBACK")
		return "", "", err
	}

	var headings []string
	seen := make(map[string]bool)
	for _, ch := range chunks {
		if ch.heading != "" && !seen[ch.heading] {
			seen[ch.heading] = true
			headings = append(headings, ch.heading)
			if len(headings) >= 6 {
				break
			}
		}
	}

	runes := []rune(text)
	headEnd := previewHead
	if headEnd > len(runes) {
		headEnd = len(runes)
	}
	head := strings.TrimRight(string(runes[:headEnd]), " \t\r\n")
	tail := ""
	if len(runes) > previewHead+previewTail {
		tail = strings.TrimLeft(string(runes[len(runes)-previewTail:]), " \t\r\n")
	}

	outline := ""
	if len(headings) > 0 {
		outline = "Headings: " + strings.Join(headings, " | ") + "\n"
	}
	nameLabel := toolName
	if nameLabel == "" {
		nameLabel = "tool"
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "[Indexed %s output: %s chars, %s lines, %d chunks -> ref_id=%s]\n",
		nameLabel, formatComma(totalChars), formatComma(totalLines), len(chunks), refID)
	sb.WriteString(outline)
	fmt.Fprintf(&sb, "--- head ---\n%s\n", head)
	if tail != "" {
		fmt.Fprintf(&sb, "--- tail ---\n%s\n", tail)
	}
	fmt.Fprintf(&sb, `[Query indexed output with ctx_search(ref_id="%s", query="...") or chunk=0..%d]`,
		refID, len(chunks)-1)
	return sb.String(), refID, nil
}

func (s *store) maybeOffload(text, toolName string, threshold int) (string, string, error) {
	if utf8.RuneCountInString(text) <= threshold {
		return text, "", nil
	}
	return s.index(text, toolName)
}

func (s *store) search(refID, query string, chunk *int, limit int) map[string]any {
	rid := strings.TrimSpace(refID)
	db, err := s.open()
	if err != nil {
		return map[string]any{"ok": false, "error": err.Error()}
	}
	defer db.Close()

	metaRows, err := db.QueryAll("SELECT chunk_count FROM refs WHERE ref_id = ?", rid)
	if err != nil {
		return map[string]any{"ok": false, "error": err.Error()}
	}
	if len(metaRows) == 0 {
		return map[string]any{"ok": false, "error": fmt.Sprintf("unknown ref_id %q", rid)}
	}
	chunkCount := int(metaRows[0].Int64(0))

	if chunk != nil {
		rows, err := db.QueryAll(
			"SELECT chunk_idx, heading, body FROM chunks_fts WHERE ref_id = ? AND chunk_idx = ?",
			rid, *chunk,
		)
		if err != nil {
			return map[string]any{"ok": false, "error": err.Error()}
		}
		if len(rows) == 0 {
			return map[string]any{
				"ok":    false,
				"error": fmt.Sprintf("chunk %d out of range (0..%d)", *chunk, chunkCount-1),
			}
		}
		return map[string]any{
			"ok":          true,
			"ref_id":      rid,
			"chunk_count": chunkCount,
			"matches": []map[string]any{{
				"chunk":   int(rows[0].Int64(0)),
				"heading": rows[0].String(1),
				"body":    rows[0].String(2),
			}},
		}
	}

	if limit < 1 {
		limit = 1
	} else if limit > 10 {
		limit = 10
	}

	ftsQ := sanitizeFTSQuery(query)
	var rows []sqlite.Row
	if ftsQ == "" {
		rows, err = db.QueryAll(
			"SELECT chunk_idx, heading, body FROM chunks_fts WHERE ref_id = ? LIMIT ?",
			rid, limit,
		)
	} else {
		rows, err = db.QueryAll(
			"SELECT chunk_idx, heading, body FROM chunks_fts "+
				"WHERE ref_id = ? AND chunks_fts MATCH ? "+
				"ORDER BY bm25(chunks_fts, 5.0, 1.0) LIMIT ?",
			rid, ftsQ, limit,
		)
		if err != nil {
			like := "%" + query + "%"
			rows, err = db.QueryAll(
				"SELECT chunk_idx, heading, body FROM chunks_fts "+
					"WHERE ref_id = ? AND (body LIKE ? OR heading LIKE ?) LIMIT ?",
				rid, like, like, limit,
			)
		}
	}
	if err != nil {
		return map[string]any{"ok": false, "error": err.Error()}
	}
	matches := make([]map[string]any, 0, len(rows))
	for _, r := range rows {
		matches = append(matches, map[string]any{
			"chunk":   int(r.Int64(0)),
			"heading": r.String(1),
			"body":    r.String(2),
		})
	}
	return map[string]any{
		"ok":          true,
		"ref_id":      rid,
		"query":       query,
		"chunk_count": chunkCount,
		"matches":     matches,
	}
}

func argString(args map[string]any, key, def string) string {
	v, ok := args[key]
	if !ok || v == nil {
		return def
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprintf("%v", v)
}

func argInt(args map[string]any, key string, def int) int {
	v, ok := args[key]
	if !ok || v == nil {
		return def
	}
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	case int64:
		return int(n)
	default:
		return def
	}
}

func argOptInt(args map[string]any, key string) *int {
	v, ok := args[key]
	if !ok || v == nil {
		return nil
	}
	switch n := v.(type) {
	case float64:
		x := int(n)
		return &x
	case int:
		x := n
		return &x
	case int64:
		x := int(n)
		return &x
	default:
		return nil
	}
}

func buildServer(dbPath, defaultCWD string) (*mcp.Server, error) {
	st, err := newStore(dbPath)
	if err != nil {
		return nil, err
	}

	srv := mcp.NewServer("ctx-fts", "1.0.0", "")

	srv.AddTool(mcp.ToolDef{
		Name: "ctx_run",
		Description: "Run a local shell command; if output exceeds `threshold` chars (default 4000), index the full " +
			"stdout+stderr into local SQLite FTS5 and return a compact preview + ref_id instead of flooding context.\n\n" +
			"Use `ctx_search(ref_id, query)` or `ctx_search(ref_id, chunk=N)` to inspect indexed slices.",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"command":   map[string]any{"type": "string", "title": "Command"},
				"cwd":       map[string]any{"type": "string", "default": "", "title": "Cwd"},
				"timeout":   map[string]any{"type": "integer", "default": 60, "title": "Timeout"},
				"threshold": map[string]any{"type": "integer", "default": 4000, "title": "Threshold"},
			},
			"required": []string{"command"},
		},
		Handler: func(args map[string]any) (any, error) {
			command := argString(args, "command", "")
			cwd := argString(args, "cwd", "")
			timeout := argInt(args, "timeout", 60)
			threshold := argInt(args, "threshold", defaultThreshold)

			clampedTimeout := timeout
			if clampedTimeout < 1 {
				clampedTimeout = 1
			} else if clampedTimeout > 300 {
				clampedTimeout = 300
			}
			if threshold < 500 {
				threshold = 500
			}
			workdir := defaultCWD
			if cwd != "" {
				workdir = expandHome(cwd)
			}

			ctx, cancel := context.WithTimeout(context.Background(), time.Duration(clampedTimeout)*time.Second)
			defer cancel()

			cmd := exec.CommandContext(ctx, "/bin/sh", "-c", command)
			cmd.Dir = workdir
			cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
			cmd.WaitDelay = 2 * time.Second
			cmd.Cancel = func() error {
				if cmd.Process != nil {
					_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
				}
				return nil
			}
			var stdout, stderr bytes.Buffer
			cmd.Stdout = &stdout
			cmd.Stderr = &stderr

			runErr := cmd.Run()
			if errors.Is(ctx.Err(), context.DeadlineExceeded) {
				return fmt.Sprintf("[error] command timed out after %ds", clampedTimeout), nil
			}
			rc := 0
			if runErr != nil {
				var exitErr *exec.ExitError
				if errors.As(runErr, &exitErr) {
					rc = exitErr.ExitCode()
				} else {
					return fmt.Sprintf("[error] %v", runErr), nil
				}
			}

			combined := stdout.String()
			if stderr.Len() > 0 {
				if combined != "" {
					combined += "\n--- stderr ---\n"
				}
				combined += stderr.String()
			}
			full := fmt.Sprintf("[exit %d]\n%s", rc, combined)
			out, _, err := st.maybeOffload(full, "ctx_run", threshold)
			if err != nil {
				return fmt.Sprintf("[error] %v", err), nil
			}
			return out, nil
		},
	})

	srv.AddTool(mcp.ToolDef{
		Name:        "ctx_index_file",
		Description: "Index a large local file into SQLite FTS5 and return a compact preview + ref_id (files <= threshold return verbatim).",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path":      map[string]any{"type": "string", "title": "Path"},
				"threshold": map[string]any{"type": "integer", "default": 4000, "title": "Threshold"},
			},
			"required": []string{"path"},
		},
		Handler: func(args map[string]any) (any, error) {
			p := expandHome(argString(args, "path", ""))
			threshold := argInt(args, "threshold", defaultThreshold)
			if threshold < 500 {
				threshold = 500
			}
			info, err := os.Stat(p)
			if err != nil || info.IsDir() {
				return fmt.Sprintf("[error] file not found: %s", p), nil
			}
			raw, err := os.ReadFile(p)
			if err != nil {
				return fmt.Sprintf("[error] %v", err), nil
			}
			text := strings.ToValidUTF8(string(raw), "\uFFFD")
			out, _, err := st.maybeOffload(text, filepath.Base(p), threshold)
			if err != nil {
				return fmt.Sprintf("[error] %v", err), nil
			}
			return out, nil
		},
	})

	srv.AddTool(mcp.ToolDef{
		Name:        "ctx_search",
		Description: "Search an indexed output (`ref_id`) with SQLite FTS5 BM25 + Porter stemming, or read a specific 0-based `chunk`.",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"ref_id": map[string]any{"type": "string", "title": "Ref Id"},
				"query":  map[string]any{"type": "string", "default": "", "title": "Query"},
				"chunk":  map[string]any{"anyOf": []any{map[string]any{"type": "integer"}, map[string]any{"type": "null"}}, "default": nil, "title": "Chunk"},
				"limit":  map[string]any{"type": "integer", "default": 5, "title": "Limit"},
			},
			"required": []string{"ref_id"},
		},
		Handler: func(args map[string]any) (any, error) {
			refID := argString(args, "ref_id", "")
			query := argString(args, "query", "")
			chunk := argOptInt(args, "chunk")
			limit := argInt(args, "limit", 5)
			res := st.search(refID, query, chunk, limit)
			b, err := json.MarshalIndent(res, "", "  ")
			if err != nil {
				return "", err
			}
			return string(b), nil
		},
	})

	return srv, nil
}

func resolveConfig(dbFlag, cwdFlag string) (dbPath, defaultCWD string) {
	dbPath = dbFlag
	if dbPath == "" {
		dbPath = os.Getenv("CTX_FTS_DB")
	}
	if dbPath == "" {
		dbPath = defaultDBRelPath
	}
	dbPath = expandHome(dbPath)

	defaultCWD = cwdFlag
	if defaultCWD == "" {
		defaultCWD = os.Getenv("CTX_FTS_CWD")
	}
	if defaultCWD != "" {
		defaultCWD = expandHome(defaultCWD)
	} else {
		wd, err := os.Getwd()
		if err != nil || wd == "" {
			wd, _ = os.UserHomeDir()
		}
		defaultCWD = wd
	}
	return dbPath, defaultCWD
}

func main() {
	dbFlag := flag.String("db", "", "Path to SQLite FTS5 database (overrides CTX_FTS_DB; default ~/.cache/ctx_fts/store.db)")
	cwdFlag := flag.String("cwd", "", "Default working directory for ctx_run (overrides CTX_FTS_CWD; default current directory)")
	flag.Parse()

	dbPath, defaultCWD := resolveConfig(*dbFlag, *cwdFlag)

	srv, err := buildServer(dbPath, defaultCWD)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ctx-fts-mcp init failed: %v\n", err)
		os.Exit(1)
	}
	if err := srv.ServeStdio(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintf(os.Stderr, "ctx-fts-mcp serve failed: %v\n", err)
		os.Exit(1)
	}
}
