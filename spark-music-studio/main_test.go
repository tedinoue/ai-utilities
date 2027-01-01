package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeFakeWAV(t *testing.T, path string, seconds int) {
	t.Helper()
	sr := uint32(48000)
	ch := uint16(2)
	bps := uint16(16)
	byteRate := sr * uint32(ch) * uint32(bps/8)
	dataSize := byteRate * uint32(seconds)
	buf := new(bytes.Buffer)
	buf.WriteString("RIFF")
	_ = binary.Write(buf, binary.LittleEndian, uint32(36+dataSize))
	buf.WriteString("WAVEfmt ")
	_ = binary.Write(buf, binary.LittleEndian, uint32(16))
	_ = binary.Write(buf, binary.LittleEndian, uint16(1))
	_ = binary.Write(buf, binary.LittleEndian, ch)
	_ = binary.Write(buf, binary.LittleEndian, sr)
	_ = binary.Write(buf, binary.LittleEndian, byteRate)
	_ = binary.Write(buf, binary.LittleEndian, ch*(bps/8))
	_ = binary.Write(buf, binary.LittleEndian, bps)
	buf.WriteString("data")
	_ = binary.Write(buf, binary.LittleEndian, dataSize)
	buf.Write(make([]byte, dataSize))
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestMakeSlugAndPrettyTitle(t *testing.T) {
	s := makeSlug("  Hello, World! 2027  ")
	if !strings.HasPrefix(s, "studio_") || !strings.HasSuffix(s, "_hello_world_2027") {
		t.Fatalf("unexpected slug: %q", s)
	}
	if got := prettyTitle("studio_midnight_rain"); got != "Midnight Rain" {
		t.Fatalf("prettyTitle=%q, want Midnight Rain", got)
	}
}

func TestWavDuration(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "song.wav")
	writeFakeWAV(t, p, 2)
	dur, sz := wavDuration(p)
	if dur < 1.99 || dur > 2.01 {
		t.Fatalf("duration=%f, want ~2.0", dur)
	}
	if sz <= 0 {
		t.Fatalf("expected positive sizeMB, got %f", sz)
	}
}

func TestExtractABCScore(t *testing.T) {
	dir := t.TempDir()
	ev := filepath.Join(dir, "events.jsonl")
	dst := filepath.Join(dir, "score.abc")
	lines := strings.Join([]string{
		`{"event":"plan","text":"verse chorus"}`,
		`{"event":"abc","text":"X:1\nT:Partial"}`,
		`{"event":"abc","text":"X:1\nT:Full\nK:C\nCDEF|"}`,
		`{"event":"music","tokens":100}`,
	}, "\n")
	if err := os.WriteFile(ev, []byte(lines), 0o644); err != nil {
		t.Fatal(err)
	}
	extractABCScore(ev, dst)
	got, err := os.ReadFile(dst)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got), "T:Full") || !strings.Contains(string(got), "CDEF|") {
		t.Fatalf("unexpected extracted ABC: %q", string(got))
	}
}

func TestHTTPRoutesAndSecurity(t *testing.T) {
	lib := t.TempDir()
	trackDir := filepath.Join(lib, "studio_20270101_000000_demo")
	if err := os.MkdirAll(trackDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeFakeWAV(t, filepath.Join(trackDir, "song.wav"), 1)
	if err := os.WriteFile(filepath.Join(trackDir, "score.abc"), []byte("X:1\nK:C\nCDEF|\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(trackDir, "meta.json"), []byte(`{"id":"studio_20270101_000000_demo","title":"Demo Song","style":"Indie folk"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	studio := NewStudio(Config{MusicDir: lib, AcePython: "/nonexistent/python", AceModels: "/nonexistent/models", AceLMBackend: "nanovllm", AceLMSubdir: "lm-int4", AceBits: "4"})

	// 1. Index HTML
	rr := httptest.NewRecorder()
	studio.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/", nil))
	if rr.Code != http.StatusOK || !strings.Contains(rr.Body.String(), "Spark Music Studio") {
		t.Fatalf("GET / failed: code=%d", rr.Code)
	}

	// 2. Health check
	rr = httptest.NewRecorder()
	studio.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/health", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("GET /api/health code=%d", rr.Code)
	}
	var health map[string]any
	if err := json.Unmarshal(rr.Body.Bytes(), &health); err != nil {
		t.Fatal(err)
	}
	if health["track_count"] != float64(1) {
		t.Fatalf("expected track_count=1, got %v", health["track_count"])
	}

	// 3. Tracks list shows has_score=true
	rr = httptest.NewRecorder()
	studio.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/tracks", nil))
	var tr struct {
		Tracks []TrackMeta `json:"tracks"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &tr); err != nil || len(tr.Tracks) != 1 {
		t.Fatalf("GET /api/tracks unexpected: %v %s", err, rr.Body.String())
	}
	if !tr.Tracks[0].HasScore || tr.Tracks[0].Title != "Demo Song" {
		t.Fatalf("unexpected track metadata: %+v", tr.Tracks[0])
	}

	// 4. Reject missing style, invalid engine, out-of-range duration/chars, and path traversal in score_from
	tooLong := `{"style":"jazz","lyrics":"` + strings.Repeat("a", 4100) + `"}`
	for _, body := range []string{`{"title":"x"}`, `{"style":"jazz","engine":"unknown"}`, `{"style":"jazz","duration":999}`, `{"style":"jazz","seed":-1}`, tooLong, `{"style":"jazz","score_from":"../etc"}`} {
		rr = httptest.NewRecorder()
		studio.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/api/generate", strings.NewReader(body)))
		if rr.Code != http.StatusBadRequest {
			t.Fatalf("POST /api/generate %s: code=%d, want 400", body[:min(len(body), 60)], rr.Code)
		}
	}

	// 5. Reject path traversal and non-wav on /audio/
	for _, path := range []string{"/audio/../../etc/passwd.wav", "/audio/studio_20270101_000000_demo/meta.json"} {
		rr = httptest.NewRecorder()
		studio.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, path, nil))
		if rr.Code != http.StatusForbidden {
			t.Fatalf("GET %s: code=%d, want 403", path, rr.Code)
		}
	}

	// 6. DELETE /api/tracks rejects traversal and deletes valid track cleanly
	rr = httptest.NewRecorder()
	studio.ServeHTTP(rr, httptest.NewRequest(http.MethodDelete, "/api/tracks?id=../escape", nil))
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("DELETE traversal code=%d, want 400", rr.Code)
	}
	rr = httptest.NewRecorder()
	studio.ServeHTTP(rr, httptest.NewRequest(http.MethodDelete, "/api/tracks?id=studio_20270101_000000_demo", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("DELETE valid track code=%d, want 200", rr.Code)
	}
	if _, err := os.Stat(trackDir); !os.IsNotExist(err) {
		t.Fatalf("expected track dir removed, err=%v", err)
	}
}
