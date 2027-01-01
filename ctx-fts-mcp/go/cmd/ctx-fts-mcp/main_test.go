package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

func TestStoreSmallPassthroughAndBM25Porter(t *testing.T) {
	tmp := t.TempDir()
	st, err := newStore(filepath.Join(tmp, "test.db"))
	if err != nil {
		t.Fatal(err)
	}

	// Small output passes through untouched
	out, ref, err := st.maybeOffload("short ok output", "ctx_run", 500)
	if err != nil {
		t.Fatal(err)
	}
	if out != "short ok output" || ref != "" {
		t.Fatalf("expected passthrough, got out=%q ref=%q", out, ref)
	}

	// Large output gets indexed + searchable with Porter stemming ("connections" -> "connection")
	var filler strings.Builder
	for i := 0; i < 400; i++ {
		fmt.Fprintf(&filler, "INFO line %d: normal heartbeat tick ok\n", i)
	}
	needle := "## Failure Section\nERROR: database connection refused on port 5432 during migration\n"
	big := filler.String() + needle + filler.String()

	preview, ref, err := st.maybeOffload(big, "ctx_run", 6000)
	if err != nil {
		t.Fatal(err)
	}
	if ref == "" || !strings.Contains(preview, "ref_id="+ref) || !strings.Contains(preview, "ctx_search(") {
		t.Fatalf("unexpected preview: %s", preview)
	}
	if !strings.Contains(preview, "Headings: ## Failure Section") {
		t.Fatalf("preview missing heading outline: %s", preview)
	}
	if len(preview) >= 2000 {
		t.Fatalf("preview too large: %d chars", len(preview))
	}

	res := st.search(ref, "connections refused 5432", nil, 5)
	if ok, _ := res["ok"].(bool); !ok {
		t.Fatalf("search failed: %+v", res)
	}
	matches := res["matches"].([]map[string]any)
	if len(matches) == 0 || !strings.Contains(matches[0]["body"].(string), "port 5432") {
		t.Fatalf("BM25+Porter search missed needle: %+v", matches)
	}

	// Chunk 0 read
	zero := 0
	c0 := st.search(ref, "", &zero, 5)
	if ok, _ := c0["ok"].(bool); !ok {
		t.Fatalf("chunk 0 failed: %+v", c0)
	}

	// Out-of-range chunk
	oob := 9999
	coob := st.search(ref, "", &oob, 5)
	if ok, _ := coob["ok"].(bool); ok {
		t.Fatalf("out-of-range chunk should fail: %+v", coob)
	}

	// Empty query returns initial chunks up to clamped limit
	emptyRes := st.search(ref, "", nil, 2)
	if ok, _ := emptyRes["ok"].(bool); !ok {
		t.Fatalf("empty query failed: %+v", emptyRes)
	}
	if got := len(emptyRes["matches"].([]map[string]any)); got != 2 {
		t.Fatalf("expected 2 chunks for empty query with limit=2, got %d", got)
	}

	// Unknown ref_id -> ok: false
	bad := st.search("deadbeef", "x", nil, 5)
	if ok, _ := bad["ok"].(bool); ok {
		t.Fatalf("unknown ref_id should return ok:false")
	}
}

func TestChunkTextAndSanitizeFTSQuery(t *testing.T) {
	// Empty input returns a single empty chunk
	emptyChunks := chunkText("", 1200)
	if len(emptyChunks) != 1 || emptyChunks[0].body != "" {
		t.Fatalf("unexpected empty chunks: %+v", emptyChunks)
	}

	// Heading-aware split after >200 chars + CRLF normalization
	doc := "# Intro\r\n" + strings.Repeat("alpha beta gamma line\r\n", 15) +
		"## Details\r\nsecond section body\r\n" +
		"def helper_fn():\r\n    return 42\r\n"
	chunks := chunkText(doc, 1200)
	if len(chunks) < 2 {
		t.Fatalf("expected heading split, got %d chunks", len(chunks))
	}
	if chunks[0].heading != "# Intro" {
		t.Fatalf("unexpected chunk[0] heading: %q", chunks[0].heading)
	}
	if chunks[1].heading != "## Details" && chunks[1].heading != "def helper_fn():" {
		t.Fatalf("unexpected chunk[1] heading: %q", chunks[1].heading)
	}

	// Query sanitization: special chars quoted, FTS5 keywords quoted, capped at 12 tokens
	q := sanitizeFTSQuery(`NOT NULL /var/log/app.log foo-bar:8080 *** ???`)
	want := `"NOT" NULL "/var/log/app.log" "foo-bar:8080"`
	if q != want {
		t.Fatalf("sanitizeFTSQuery got %q, want %q", q, want)
	}

	many := sanitizeFTSQuery("t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11 t12 t13 t14")
	if len(strings.Fields(many)) != 12 {
		t.Fatalf("expected 12 tokens max, got %q", many)
	}

	if got := sanitizeFTSQuery("!!! ??? ***"); got != "" {
		t.Fatalf("symbol-only query should sanitize to empty, got %q", got)
	}
}

func TestFTSQueryWithBooleanKeywords(t *testing.T) {
	tmp := t.TempDir()
	st, err := newStore(filepath.Join(tmp, "kw.db"))
	if err != nil {
		t.Fatal(err)
	}
	body := strings.Repeat("filler line\n", 50) + "ERROR: column user_id violates NOT NULL constraint\n"
	_, ref, err := st.index(body, "test")
	if err != nil {
		t.Fatal(err)
	}
	res := st.search(ref, "NOT NULL constraint", nil, 5)
	if ok, _ := res["ok"].(bool); !ok {
		t.Fatalf("keyword search failed: %+v", res)
	}
	matches := res["matches"].([]map[string]any)
	if len(matches) == 0 || !strings.Contains(matches[0]["body"].(string), "NOT NULL") {
		t.Fatalf("expected match for NOT NULL, got %+v", matches)
	}
}

func TestResolveConfig(t *testing.T) {
	t.Setenv("CTX_FTS_DB", "/tmp/env.db")
	t.Setenv("CTX_FTS_CWD", "/tmp")

	db, cwd := resolveConfig("", "")
	if db != "/tmp/env.db" || cwd != "/tmp" {
		t.Fatalf("env resolution failed: db=%q cwd=%q", db, cwd)
	}

	db, cwd = resolveConfig("/tmp/flag.db", "/var")
	if db != "/tmp/flag.db" || cwd != "/var" {
		t.Fatalf("flag override failed: db=%q cwd=%q", db, cwd)
	}

	t.Setenv("CTX_FTS_DB", "")
	t.Setenv("CTX_FTS_CWD", "")
	wd, _ := os.Getwd()
	home, _ := os.UserHomeDir()
	db, cwd = resolveConfig("", "")
	wantDB := filepath.Join(home, ".cache", "ctx_fts", "store.db")
	if db != wantDB {
		t.Fatalf("default db got %q, want %q", db, wantDB)
	}
	if cwd != wd {
		t.Fatalf("default cwd got %q, want %q", cwd, wd)
	}
}

func TestMCPStdioRoundTripAndTimeout(t *testing.T) {
	tmp := t.TempDir()
	srv, err := buildServer(filepath.Join(tmp, "mcp.db"), tmp)
	if err != nil {
		t.Fatal(err)
	}

	// 1. initialize
	resp := srv.HandleLine([]byte(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}`))
	if resp == nil || resp.Error != nil {
		t.Fatalf("initialize failed: %+v", resp)
	}

	// 2. tools/list has all 3 tools
	resp = srv.HandleLine([]byte(`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`))
	if resp == nil || resp.Error != nil {
		t.Fatalf("tools/list failed: %+v", resp)
	}
	b, _ := json.Marshal(resp.Result)
	for _, name := range []string{"ctx_run", "ctx_index_file", "ctx_search"} {
		if !strings.Contains(string(b), name) {
			t.Fatalf("tools/list missing %s: %s", name, string(b))
		}
	}

	// 3. ctx_index_file + ctx_search round trip (including invalid UTF-8 bytes)
	bigFile := filepath.Join(tmp, "big.log")
	content := strings.Repeat("normal log line alpha beta\n", 300) +
		"## Target Alert\nFATAL: widget_flux_capacitor overheated at 999C \xff\xfe\n" +
		strings.Repeat("normal log line gamma delta\n", 300)
	if err := os.WriteFile(bigFile, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}

	callIdx, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      3,
		"method":  "tools/call",
		"params":  map[string]any{"name": "ctx_index_file", "arguments": map[string]any{"path": bigFile, "threshold": 1000}},
	})
	resp = srv.HandleLine(callIdx)
	resMap := resp.Result.(map[string]any)
	text := resMap["content"].([]map[string]any)[0]["text"].(string)
	m := regexp.MustCompile(`ref_id=([0-9a-f]+)`).FindStringSubmatch(text)
	if len(m) != 2 {
		t.Fatalf("expected ref_id in preview, got: %s", text)
	}

	callSearch, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      4,
		"method":  "tools/call",
		"params":  map[string]any{"name": "ctx_search", "arguments": map[string]any{"ref_id": m[1], "query": "widget_flux_capacitor overheated"}},
	})
	resp = srv.HandleLine(callSearch)
	searchText := resp.Result.(map[string]any)["content"].([]map[string]any)[0]["text"].(string)
	if !strings.Contains(searchText, "999C") {
		t.Fatalf("ctx_search missed target: %s", searchText)
	}

	// 4. ctx_index_file missing file
	callMissing, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      5,
		"method":  "tools/call",
		"params":  map[string]any{"name": "ctx_index_file", "arguments": map[string]any{"path": filepath.Join(tmp, "nope.log")}},
	})
	resp = srv.HandleLine(callMissing)
	missingText := resp.Result.(map[string]any)["content"].([]map[string]any)[0]["text"].(string)
	if !strings.Contains(missingText, "[error] file not found:") {
		t.Fatalf("expected file not found error, got: %q", missingText)
	}

	// 5. ctx_run small output + stderr + non-zero exit code
	callRun, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      6,
		"method":  "tools/call",
		"params":  map[string]any{"name": "ctx_run", "arguments": map[string]any{"command": "echo out_line; echo err_line >&2; exit 3"}},
	})
	resp = srv.HandleLine(callRun)
	runText := resp.Result.(map[string]any)["content"].([]map[string]any)[0]["text"].(string)
	if !strings.Contains(runText, "[exit 3]\nout_line\n\n--- stderr ---\nerr_line") {
		t.Fatalf("unexpected ctx_run output: %q", runText)
	}

	// 6. ctx_run timeout kills entire process group (including background child holding stdout)
	start := time.Now()
	callTimeout, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      7,
		"method":  "tools/call",
		"params":  map[string]any{"name": "ctx_run", "arguments": map[string]any{"command": "sleep 30 & sleep 30", "timeout": 1}},
	})
	resp = srv.HandleLine(callTimeout)
	elapsed := time.Since(start)
	timeoutText := resp.Result.(map[string]any)["content"].([]map[string]any)[0]["text"].(string)
	if !strings.Contains(timeoutText, "[error] command timed out after 1s") {
		t.Fatalf("unexpected timeout response: %q", timeoutText)
	}
	if elapsed > 5*time.Second {
		t.Fatalf("timeout took too long (%v); process group kill may have leaked child", elapsed)
	}

	// 7. Concurrent ServeStdio pipe test (validates mutex & race safety)
	var inBuf bytes.Buffer
	for i := 10; i < 16; i++ {
		fmt.Fprintf(&inBuf, `{"jsonrpc":"2.0","id":%d,"method":"ping"}`+"\n", i)
	}
	fmt.Fprintf(&inBuf, `{"jsonrpc":"2.0","method":"notifications/initialized"}`+"\n")
	var outBuf bytes.Buffer
	if err := srv.ServeStdio(&inBuf, &outBuf); err != nil {
		t.Fatalf("ServeStdio failed: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(outBuf.String()), "\n")
	if len(lines) != 6 {
		t.Fatalf("expected 6 ping responses (notification produces none), got %d: %s", len(lines), outBuf.String())
	}
}
