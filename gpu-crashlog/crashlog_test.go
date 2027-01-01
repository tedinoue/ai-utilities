package main

import (
	"bytes"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestFormatVitalsRowMatchesHeaderColumns(t *testing.T) {
	headerCols := strings.Split(tsvHead, "\t")
	sample := VitalsSample{
		ISOTime:    "2026-05-01T12:34:56",
		UptimeSec:  "4321.50",
		GPU:        [6]string{"68", "245.5", "99", "2100", "0x0000000000000000", "P0"},
		ZoneMaxC:   "72.5",
		CPUBusyPct: "37",
		MemAvailKB: "65432100",
		SwapFreeKB: "8388608",
		PSIMemSome: "0.12",
		PSIMemFull: "0.00",
		PSICPUSome: "1.45",
		PSIIOFull:  "0.03",
		Load1:      "2.14",
		EngRunning: "4",
		EngQueued:  "2",
		SchedState: "R",
		SchedWchan: "",
	}
	row := formatVitalsRow(sample)
	rowCols := strings.Split(row, "\t")
	if len(rowCols) != len(headerCols) {
		t.Fatalf("column mismatch: got %d, want %d\nrow=%q", len(rowCols), len(headerCols), row)
	}
	if rowCols[0] != "2026-05-01T12:34:56" || rowCols[2] != "68" || rowCols[12] != "0.12" || rowCols[19] != "R" {
		t.Fatalf("unexpected column placement: %#v", rowCols)
	}
}

func TestDailyWriterHeaderRotationAndNoDuplicateHeader(t *testing.T) {
	td := t.TempDir()
	w := &dailyWriter{dir: td, prefix: "vitals", ext: "tsv", header: tsvHead}
	defer w.Close()

	day1 := time.Date(2026, 6, 10, 23, 59, 59, 0, time.Local)
	day2 := time.Date(2026, 6, 11, 0, 0, 1, 0, time.Local)

	if err := w.appendLine(day1, "row1"); err != nil {
		t.Fatal(err)
	}
	if err := w.appendLine(day1, "row2"); err != nil {
		t.Fatal(err)
	}
	if err := w.appendLine(day2, "row3"); err != nil {
		t.Fatal(err)
	}

	// Simulate restart writing to an already-existing day2 file.
	w2 := &dailyWriter{dir: td, prefix: "vitals", ext: "tsv", header: tsvHead}
	defer w2.Close()
	if err := w2.appendLine(day2, "row4"); err != nil {
		t.Fatal(err)
	}

	raw1, err := os.ReadFile(filepath.Join(td, "vitals-20260610.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	lines1 := strings.Split(strings.TrimSpace(string(raw1)), "\n")
	if len(lines1) != 3 || lines1[0] != tsvHead || lines1[1] != "row1" || lines1[2] != "row2" {
		t.Fatalf("unexpected day1 lines: %#v", lines1)
	}

	raw2, err := os.ReadFile(filepath.Join(td, "vitals-20260611.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	lines2 := strings.Split(strings.TrimSpace(string(raw2)), "\n")
	if len(lines2) != 3 || lines2[0] != tsvHead || lines2[1] != "row3" || lines2[2] != "row4" {
		t.Fatalf("unexpected day2 lines (duplicate header check): %#v", lines2)
	}
}

func TestParsePSIAndReadPSI(t *testing.T) {
	memPSI := "some avg10=12.34 avg60=5.67 avg300=1.23 total=987654\nfull avg10=4.56 avg60=1.11 avg300=0.22 total=123456\n"
	cpuPSI := "some avg10=0.89 avg60=0.45 avg300=0.10 total=5555\n"

	if got := parsePSI(memPSI, "some"); got != "12.34" {
		t.Fatalf("mem some avg10: got %q, want 12.34", got)
	}
	if got := parsePSI(memPSI, "full"); got != "4.56" {
		t.Fatalf("mem full avg10: got %q, want 4.56", got)
	}
	if got := parsePSI(cpuPSI, "some"); got != "0.89" {
		t.Fatalf("cpu some avg10: got %q, want 0.89", got)
	}
	if got := parsePSI(cpuPSI, "full"); got != "" {
		t.Fatalf("cpu full avg10 should be empty, got %q", got)
	}

	td := t.TempDir()
	if err := os.WriteFile(filepath.Join(td, "memory"), []byte(memPSI), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := readPSI(td, "memory", "full"); got != "4.56" {
		t.Fatalf("readPSI memory/full: got %q, want 4.56", got)
	}
	if got := readPSI(td, "io", "full"); got != "" {
		t.Fatalf("missing PSI file should return empty, got %q", got)
	}
}

func TestParseMeminfoCPUTimesAndZoneMax(t *testing.T) {
	memRaw := "MemTotal:       131072000 kB\nMemFree:         2000000 kB\nMemAvailable:   64000000 kB\nSwapTotal:      16777216 kB\nSwapFree:       16000000 kB\n"
	ma, sf := parseMeminfo(strings.NewReader(memRaw))
	if ma != "64000000" || sf != "16000000" {
		t.Fatalf("meminfo mismatch: got %q, %q", ma, sf)
	}

	cpuRaw := "cpu  100 10 40 800 50 0 0 0 0 0\ncpu0 50 5 20 400 25 0 0 0 0 0\n"
	tot, idle := parseCPUTimes(strings.NewReader(cpuRaw))
	if tot != 1000 || idle != 850 {
		t.Fatalf("cpu times mismatch: got tot=%d idle=%d, want 1000, 850", tot, idle)
	}

	td := t.TempDir()
	z0 := filepath.Join(td, "temp0")
	z1 := filepath.Join(td, "temp1")
	zBad := filepath.Join(td, "temp_bad")
	_ = os.WriteFile(z0, []byte("54300\n"), 0o644)
	_ = os.WriteFile(z1, []byte("71800\n"), 0o644)
	_ = os.WriteFile(zBad, []byte("notanumber\n"), 0o644)
	if got := readZoneMax([]string{z0, z1, zBad, filepath.Join(td, "missing")}); got != "71.8" {
		t.Fatalf("zone max: got %q, want 71.8", got)
	}
	if got := readZoneMax([]string{zBad}); got != "" {
		t.Fatalf("invalid-only zones should return empty, got %q", got)
	}
}

func TestGPUStalenessAndCSVParsing(t *testing.T) {
	cols := parseGPUCSVLine(" 62, 180.45, 88, 1980, 0x0000000000000004, P0 ")
	want := [6]string{"62", "180.45", "88", "1980", "0x0000000000000004", "P0"}
	if cols != want {
		t.Fatalf("parseGPUCSVLine: got %v, want %v", cols, want)
	}

	g := &gpuState{staleAfter: 3 * time.Second}
	t0 := time.Now()
	if got := g.get(t0); got[0] != "stale" {
		t.Fatalf("uninitialized gpuState should be stale, got %v", got)
	}
	g.set(cols, t0)
	if got := g.get(t0.Add(time.Second)); got[0] != "62" {
		t.Fatalf("expected fresh 62, got %v", got)
	}
	if got := g.get(t0.Add(5 * time.Second)); got[0] != "stale" {
		t.Fatalf("expected stale after 5s, got %v", got)
	}
}

func TestQueryEngineDisabledAndFormats(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		switch r.URL.Path {
		case "/json-nested":
			_, _ = w.Write([]byte(`{"live":{"slots":{"active":3},"queue_depth":2}}`))
		case "/json-flat":
			_, _ = w.Write([]byte(`{"num_requests_running":5,"num_requests_waiting":1}`))
		case "/prom-vllm":
			_, _ = w.Write([]byte("# HELP vllm:num_requests_running Number of running requests\nvllm:num_requests_running{model=\"m\"} 4.0\nvllm:num_requests_waiting{model=\"m\"} 7.0\n"))
		case "/prom-sglang":
			_, _ = w.Write([]byte("sglang:num_running_reqs{tp=\"0\"} 2\nsglang:num_running_reqs{tp=\"1\"} 1\nsglang:num_queue_reqs{tp=\"0\"} 3\n"))
		case "/error":
			w.WriteHeader(http.StatusInternalServerError)
		default:
			_, _ = w.Write([]byte("unrecognized payload"))
		}
	}))
	defer srv.Close()

	// Empty URL must skip probing completely (zero HTTP calls).
	r, q := queryEngine(srv.Client(), "")
	if r != "" || q != "" || hits.Load() != 0 {
		t.Fatalf("disabled engine probe should return empty with 0 hits; got (%q, %q), hits=%d", r, q, hits.Load())
	}

	cases := []struct {
		path string
		run  string
		wait string
	}{
		{"/json-nested", "3", "2"},
		{"/json-flat", "5", "1"},
		{"/prom-vllm", "4", "7"},
		{"/prom-sglang", "3", "3"},
		{"/error", "ERR", "ERR"},
		{"/unknown", "ERR", "ERR"},
	}
	for _, tc := range cases {
		gotR, gotQ := queryEngine(srv.Client(), srv.URL+tc.path)
		if gotR != tc.run || gotQ != tc.wait {
			t.Errorf("%s: got (%q, %q), want (%q, %q)", tc.path, gotR, gotQ, tc.run, tc.wait)
		}
	}
}

func TestSchedTrackerConfigurableProcessMatching(t *testing.T) {
	procDir := t.TempDir()

	writeProc := func(pid, comm, stat, wchan string) {
		pdir := filepath.Join(procDir, pid)
		if err := os.MkdirAll(pdir, 0o755); err != nil {
			t.Fatal(err)
		}
		_ = os.WriteFile(filepath.Join(pdir, "comm"), []byte(comm+"\n"), 0o644)
		_ = os.WriteFile(filepath.Join(pdir, "stat"), []byte(stat+"\n"), 0o644)
		_ = os.WriteFile(filepath.Join(pdir, "wchan"), []byte(wchan+"\n"), 0o644)
	}

	// Non-matching process and a truncated sglang comm with parentheses in stat.
	writeProc("100", "systemd", "100 (systemd) S 0 1 1", "ep_poll")
	writeProc("420", "sglang::schedul", "420 (sglang::schedul (0)) D 1 420 420", "nv_drm_fence_wait")
	writeProc("555", "llama-server", "555 (llama-server) R 1 555 555", "0")

	now := time.Now()

	// Default prefixes match sglang::schedul first (420 < 555).
	tr := &schedTracker{procRoot: procDir, prefixes: parseProcNames(defaultProcNames)}
	st, wc := tr.read(now)
	if st != "D" || wc != "nv_drm_fence_wait" {
		t.Fatalf("expected (D, nv_drm_fence_wait), got (%q, %q)", st, wc)
	}

	// Custom prefix selects llama-server and normalizes wchan "0" to "".
	tr2 := &schedTracker{procRoot: procDir, prefixes: []string{"llama-server"}}
	st, wc = tr2.read(now)
	if st != "R" || wc != "" {
		t.Fatalf("expected (R, ''), got (%q, %q)", st, wc)
	}

	// Disappeared PID reports "gone" and clears cached PID.
	if err := os.RemoveAll(filepath.Join(procDir, "555")); err != nil {
		t.Fatal(err)
	}
	st, wc = tr2.read(now.Add(time.Second))
	if st != "gone" || wc != "" {
		t.Fatalf("expected (gone, ''), got (%q, %q)", st, wc)
	}

	// Empty prefix list returns "none" without matching anything.
	trDisabled := &schedTracker{procRoot: procDir, prefixes: nil}
	st, wc = trDisabled.read(now)
	if st != "none" || wc != "" {
		t.Fatalf("expected (none, ''), got (%q, %q)", st, wc)
	}
}

func TestPostRebootBtimeAndLastReconstruction(t *testing.T) {
	td := t.TempDir()

	// Pick a concrete boot timestamp in local time and format /proc/stat btime.
	bootTime := time.Date(2026, 7, 15, 10, 0, 0, 0, time.Local)
	statPath := filepath.Join(td, "proc_stat")
	statContent := fmt.Sprintf("cpu  1 2 3 4 5\nintr 123\nbtime %d\nprocesses 42\n", bootTime.Unix())
	if err := os.WriteFile(statPath, []byte(statContent), 0o644); err != nil {
		t.Fatal(err)
	}

	logDir := filepath.Join(td, "logs")
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Write two daily vitals files spanning before and after boot.
	dayPrev := []string{
		tsvHead,
		"# START 2026-07-14T23:59:50 boot_id=old pid=10 tick=1s",
		"2026-07-14T23:59:58\t86398.0\t79\t300",
		"2026-07-14T23:59:59\t86399.0\t80\t305",
	}
	dayCur := []string{
		tsvHead,
		"2026-07-15T09:59:57\t122397.0\t84\t320",
		"2026-07-15T09:59:58\t122398.0\t86\t325",
		"2026-07-15T09:59:59\t122399.0\t89\t330",
		"# START 2026-07-15T10:00:15 boot_id=new pid=45 tick=1s",
		"2026-07-15T10:00:16\t16.0\t35\t25",
	}
	_ = os.WriteFile(filepath.Join(logDir, "vitals-20260714.tsv"), []byte(strings.Join(dayPrev, "\n")+"\n"), 0o644)
	_ = os.WriteFile(filepath.Join(logDir, "vitals-20260715.tsv"), []byte(strings.Join(dayCur, "\n")+"\n"), 0o644)

	kernCur := []string{
		"2026-07-15T09:59:57.100000-0400 host kernel: NVRM: Xid 79: GPU has fallen off the bus",
		"2026-07-15T09:59:58.200000-0400 host kernel: watchdog: BUG: soft lockup",
		"2026-07-15T10:00:05.000000-0400 host kernel: Linux version 6.8.0",
	}
	_ = os.WriteFile(filepath.Join(logDir, "kernel-20260715.log"), []byte(strings.Join(kernCur, "\n")+"\n"), 0o644)

	var buf bytes.Buffer
	if err := runLast(logDir, statPath, 3, &buf); err != nil {
		t.Fatal(err)
	}
	out := buf.String()
	if !strings.Contains(out, "current boot began 2026-07-15T10:00:00") {
		t.Fatalf("missing boot header in output:\n%s", out)
	}
	// Limit=3 should retain the final 3 pre-boot vitals lines and exclude post-boot and comment lines.
	if !strings.Contains(out, "2026-07-15T09:59:57") || !strings.Contains(out, "2026-07-15T09:59:59") {
		t.Fatalf("missing final pre-boot vitals lines:\n%s", out)
	}
	if strings.Contains(out, "2026-07-14T23:59:58") {
		t.Fatalf("expected limit=3 to trim older pre-boot line:\n%s", out)
	}
	if strings.Contains(out, "2026-07-15T10:00:16") || strings.Contains(out, "Linux version 6.8.0") {
		t.Fatalf("post-boot lines leaked into 'last' output:\n%s", out)
	}
	if !strings.Contains(out, "Xid 79") || !strings.Contains(out, "soft lockup") {
		t.Fatalf("missing pre-boot kernel lines:\n%s", out)
	}
}

func TestResolveConfigDefaultsAndOverrides(t *testing.T) {
	env := map[string]string{
		"HOME": "/tmp/testuser",
	}
	getenv := func(k string) string { return env[k] }
	lookup := func(k string) (string, bool) { v, ok := env[k]; return v, ok }

	// Non-root defaults.
	sub, cfg, err := resolveConfig(nil, getenv, lookup, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if sub != "record" {
		t.Fatalf("subcmd: got %q, want record", sub)
	}
	if cfg.Dir != "/tmp/testuser/.local/state/gpu-crashlog" {
		t.Fatalf("non-root default dir: got %q", cfg.Dir)
	}
	if cfg.EngineURL != "" {
		t.Fatalf("default engine URL must be empty, got %q", cfg.EngineURL)
	}
	if strings.Join(cfg.ProcNames, ",") != defaultProcNames {
		t.Fatalf("default proc names: got %v", cfg.ProcNames)
	}

	// Root default dir.
	_, rootCfg, err := resolveConfig(nil, getenv, lookup, 0)
	if err != nil {
		t.Fatal(err)
	}
	if rootCfg.Dir != "/var/log/gpu-crashlog" {
		t.Fatalf("root default dir: got %q", rootCfg.Dir)
	}

	// Env + CLI overrides + explicit empty proc names.
	env["CRASHLOG_DIR"] = "/var/tmp/env-logs"
	env["CRASHLOG_ENGINE"] = "http://127.0.0.1:8000/metrics"
	env["CRASHLOG_PROC_NAMES"] = ""
	sub, overCfg, err := resolveConfig([]string{"last", "--lines", "25", "--dir", "/var/tmp/flag-logs"}, getenv, lookup, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if sub != "last" || overCfg.Dir != "/var/tmp/flag-logs" || overCfg.LastLines != 25 || overCfg.EngineURL != "http://127.0.0.1:8000/metrics" || len(overCfg.ProcNames) != 0 {
		t.Fatalf("unexpected overridden config: sub=%q cfg=%+v", sub, overCfg)
	}
}

func TestPruneOldOnlyDeletesCrashlogFiles(t *testing.T) {
	td := t.TempDir()
	now := time.Now()
	oldTime := now.Add(-20 * 24 * time.Hour)
	newTime := now.Add(-2 * 24 * time.Hour)

	oldVitals := filepath.Join(td, "vitals-20260101.tsv")
	oldKernel := filepath.Join(td, "kernel-20260101.log")
	newVitals := filepath.Join(td, "vitals-20260119.tsv")
	unrelated := filepath.Join(td, "README.txt")

	for _, p := range []string{oldVitals, oldKernel, newVitals, unrelated} {
		_ = os.WriteFile(p, []byte("x"), 0o644)
	}
	for _, p := range []string{oldVitals, oldKernel, unrelated} {
		_ = os.Chtimes(p, oldTime, oldTime)
	}
	_ = os.Chtimes(newVitals, newTime, newTime)

	pruneOld(td, 14, now)

	if _, err := os.Stat(oldVitals); !os.IsNotExist(err) {
		t.Errorf("expected old vitals file to be pruned")
	}
	if _, err := os.Stat(oldKernel); !os.IsNotExist(err) {
		t.Errorf("expected old kernel file to be pruned")
	}
	if _, err := os.Stat(newVitals); err != nil {
		t.Errorf("expected recent vitals file to remain: %v", err)
	}
	if _, err := os.Stat(unrelated); err != nil {
		t.Errorf("expected unrelated file to remain untouched: %v", err)
	}
}

func TestConcurrentGPUStateAndDailyWriterRaceSafety(t *testing.T) {
	td := t.TempDir()
	g := &gpuState{staleAfter: 3 * time.Second}
	w := &dailyWriter{dir: td, prefix: "vitals", ext: "tsv", header: tsvHead}
	defer w.Close()

	now := time.Date(2026, 8, 1, 12, 0, 0, 0, time.Local)
	var wg sync.WaitGroup

	// Concurrent GPU writers.
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				g.set([6]string{fmt.Sprintf("%d", 50+id), "120", "80", "1800", "0x0", "P0"}, now.Add(time.Duration(j)*time.Millisecond))
			}
		}(i)
	}

	// Concurrent GPU readers + dailyWriter appenders.
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				cols := g.get(now.Add(time.Duration(j) * time.Millisecond))
				line := formatVitalsRow(VitalsSample{
					ISOTime: now.Format("2006-01-02T15:04:05"),
					GPU:     cols,
				})
				if err := w.appendLine(now, line); err != nil {
					t.Errorf("appendLine failed: %v", err)
				}
			}
		}(i)
	}

	wg.Wait()

	raw, err := os.ReadFile(filepath.Join(td, "vitals-20260801.tsv"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	// 1 header + 4*20 rows = 81 lines.
	if len(lines) != 81 {
		t.Fatalf("expected 81 lines after concurrent appends, got %d", len(lines))
	}
}
