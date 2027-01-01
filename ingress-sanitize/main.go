package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"
)

type serverStats struct {
	mu            sync.Mutex
	Requests      int64  `json:"requests"`
	Flagged       int64  `json:"flagged"`
	TotalStripped int64  `json:"total_stripped"`
	LastFlaggedAt string `json:"last_flagged_at,omitempty"`
}

func (s *serverStats) record(res Result) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Requests++
	s.TotalStripped += int64(res.TotalStripped)
	if res.Flagged {
		s.Flagged++
		s.LastFlaggedAt = time.Now().UTC().Format(time.RFC3339)
	}
}

func (s *serverStats) snapshot() map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	return map[string]any{
		"status":          "ok",
		"service":         "ingress-sanitize",
		"requests":        s.Requests,
		"flagged":         s.Flagged,
		"total_stripped":  s.TotalStripped,
		"last_flagged_at": s.LastFlaggedAt,
	}
}

type sanitizeReq struct {
	Text          string `json:"text"`
	HTML          bool   `json:"html"`
	Source        string `json:"source"`
	PrependBanner *bool  `json:"prepend_banner,omitempty"`
}

func runServer(addr string) error {
	st := &serverStats{}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(st.snapshot())
	})
	mux.HandleFunc("/sanitize", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, `{"error":"POST required"}`, http.StatusMethodNotAllowed)
			return
		}
		defer r.Body.Close()
		var req sanitizeReq
		if err := json.NewDecoder(io.LimitReader(r.Body, 32*1024*1024)).Decode(&req); err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": false, "error": err.Error()})
			return
		}
		banner := true
		if req.PrependBanner != nil {
			banner = *req.PrependBanner
		}
		res := Sanitize(req.Text, req.HTML, req.Source, banner)
		st.record(res)
		logFlagged(res)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(res)
	})
	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGTERM, syscall.SIGINT)
	go func() {
		<-sigCh
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}()
	fmt.Fprintf(os.Stderr, "[ingress-sanitize] listening on http://%s\n", addr)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func main() {
	isHTML := flag.Bool("html", false, "also strip HTML comments, script/style blocks, and hidden CSS elements")
	jsonOut := flag.Bool("json", false, "emit JSON result object instead of raw sanitized text")
	source := flag.String("source", "", "source URL or path for warning banner & audit log")
	noBanner := flag.Bool("no-banner", false, "do not prepend warning banner on flagged input")
	serveAddr := flag.String("serve", "", "run as loopback HTTP daemon on addr (e.g. 127.0.0.1:8397)")
	flag.Parse()

	if *serveAddr != "" {
		if err := runServer(*serveAddr); err != nil {
			fmt.Fprintf(os.Stderr, "ingress-sanitize: %v\n", err)
			os.Exit(1)
		}
		return
	}

	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ingress-sanitize: read stdin: %v\n", err)
		os.Exit(1)
	}
	res := Sanitize(string(raw), *isHTML, *source, !*noBanner)
	logFlagged(res)

	if *jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetEscapeHTML(false)
		_ = enc.Encode(res)
		return
	}
	_, _ = io.WriteString(os.Stdout, res.Text)
}
