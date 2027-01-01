package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultKeepDays  = 14
	defaultTickSec   = 1.0
	minTickSec       = 0.2
	defaultProcNames = "vllm,sglang,llama-server,ollama"
	defaultLastLines = 12
	gpuQuery         = "temperature.gpu,power.draw,utilization.gpu,clocks.sm,clocks_event_reasons.active,pstate"
	tsvHead          = "iso_time\tuptime_s\tgpu_c\tgpu_w\tgpu_util\tsm_mhz\tthrottle\tpstate\tzone_max_c\tcpu_busy_pct\tmem_avail_kb\tswap_free_kb\tpsi_mem_some10\tpsi_mem_full10\tpsi_cpu_some10\tpsi_io_full10\tload1\teng_running\teng_queued\tsched_state\tsched_wchan"
)

// Config controls the flight recorder and post-reboot inspection behavior.
type Config struct {
	Dir       string
	TickSec   float64
	KeepDays  int
	EngineURL string
	ProcNames []string
	GPUIndex  string
	LastLines int
}

// VitalsSample holds one 1 Hz row of GPU, host, PSI, engine, and scheduler telemetry.
type VitalsSample struct {
	ISOTime     string
	UptimeSec   string
	GPU         [6]string
	ZoneMaxC    string
	CPUBusyPct  string
	MemAvailKB  string
	SwapFreeKB  string
	PSIMemSome  string
	PSIMemFull  string
	PSICPUSome  string
	PSIIOFull   string
	Load1       string
	EngRunning  string
	EngQueued   string
	SchedState  string
	SchedWchan  string
}

func formatVitalsRow(s VitalsSample) string {
	return strings.Join([]string{
		s.ISOTime,
		s.UptimeSec,
		s.GPU[0], s.GPU[1], s.GPU[2], s.GPU[3], s.GPU[4], s.GPU[5],
		s.ZoneMaxC,
		s.CPUBusyPct,
		s.MemAvailKB,
		s.SwapFreeKB,
		s.PSIMemSome,
		s.PSIMemFull,
		s.PSICPUSome,
		s.PSIIOFull,
		s.Load1,
		s.EngRunning,
		s.EngQueued,
		s.SchedState,
		s.SchedWchan,
	}, "\t")
}

func defaultLogDir(euid int, getenv func(string) string) string {
	if euid == 0 {
		return "/var/log/gpu-crashlog"
	}
	if xdg := strings.TrimSpace(getenv("XDG_STATE_HOME")); xdg != "" {
		return filepath.Join(xdg, "gpu-crashlog")
	}
	if home := strings.TrimSpace(getenv("HOME")); home != "" {
		return filepath.Join(home, ".local", "state", "gpu-crashlog")
	}
	return "./crashlog"
}

func parseProcNames(raw string) []string {
	var out []string
	for _, part := range strings.Split(raw, ",") {
		p := strings.TrimSpace(part)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func resolveConfig(args []string, getenv func(string) string, lookupEnv func(string) (string, bool), euid int) (string, Config, error) {
	cfg := Config{
		Dir:       strings.TrimSpace(getenv("CRASHLOG_DIR")),
		TickSec:   defaultTickSec,
		KeepDays:  defaultKeepDays,
		EngineURL: strings.TrimSpace(getenv("CRASHLOG_ENGINE")),
		GPUIndex:  strings.TrimSpace(getenv("CRASHLOG_GPU_INDEX")),
		LastLines: defaultLastLines,
	}
	if cfg.Dir == "" {
		cfg.Dir = defaultLogDir(euid, getenv)
	}
	if raw := strings.TrimSpace(getenv("CRASHLOG_TICK")); raw != "" {
		if v, err := strconv.ParseFloat(raw, 64); err == nil && !math.IsNaN(v) && !math.IsInf(v, 0) && v >= minTickSec {
			cfg.TickSec = v
		}
	}
	if raw := strings.TrimSpace(getenv("CRASHLOG_KEEP_DAYS")); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil && v >= 1 {
			cfg.KeepDays = v
		}
	}
	if raw := strings.TrimSpace(getenv("CRASHLOG_LAST_LINES")); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil && v >= 1 {
			cfg.LastLines = v
		}
	}

	procRaw := defaultProcNames
	if envVal, ok := lookupEnv("CRASHLOG_PROC_NAMES"); ok {
		procRaw = envVal
	}

	subcmd := "record"
	flagArgs := args
	if len(args) > 0 && args[0] == "last" {
		subcmd = "last"
		flagArgs = args[1:]
	}

	fs := flag.NewFlagSet("gpu-crashlog", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&cfg.Dir, "dir", cfg.Dir, "log output directory")
	fs.Float64Var(&cfg.TickSec, "tick", cfg.TickSec, "sampling interval in seconds (min 0.2)")
	fs.IntVar(&cfg.KeepDays, "keep-days", cfg.KeepDays, "days of log files to retain")
	fs.StringVar(&cfg.EngineURL, "engine", cfg.EngineURL, "optional inference engine metrics URL (empty disables probing)")
	fs.StringVar(&procRaw, "proc-names", procRaw, "comma-separated /proc/<pid>/comm prefixes to watch")
	fs.StringVar(&cfg.GPUIndex, "gpu-index", cfg.GPUIndex, "optional nvidia-smi GPU index or UUID")
	fs.IntVar(&cfg.LastLines, "lines", cfg.LastLines, "number of pre-boot lines to print in 'last' mode")

	if err := fs.Parse(flagArgs); err != nil {
		return "", Config{}, err
	}
	if fs.NArg() > 0 {
		if subcmd == "record" && fs.Arg(0) == "last" && fs.NArg() == 1 {
			subcmd = "last"
		} else {
			return "", Config{}, fmt.Errorf("unexpected arguments: %v", fs.Args())
		}
	}
	if cfg.TickSec < minTickSec || math.IsNaN(cfg.TickSec) || math.IsInf(cfg.TickSec, 0) {
		return "", Config{}, fmt.Errorf("tick must be >= %.1fs", minTickSec)
	}
	if cfg.KeepDays < 1 {
		return "", Config{}, errors.New("keep-days must be >= 1")
	}
	if cfg.LastLines < 1 {
		return "", Config{}, errors.New("lines must be >= 1")
	}
	cfg.ProcNames = parseProcNames(procRaw)
	return subcmd, cfg, nil
}

type gpuState struct {
	mu         sync.Mutex
	line       [6]string
	at         time.Time
	staleAfter time.Duration
}

func (g *gpuState) set(cols [6]string, now time.Time) {
	g.mu.Lock()
	g.line = cols
	g.at = now
	g.mu.Unlock()
}

func (g *gpuState) get(now time.Time) [6]string {
	g.mu.Lock()
	defer g.mu.Unlock()
	ttl := g.staleAfter
	if ttl <= 0 {
		ttl = 3 * time.Second
	}
	if g.at.IsZero() || now.Sub(g.at) > ttl {
		return [6]string{"stale", "stale", "stale", "stale", "stale", "stale"}
	}
	return g.line
}

func parseGPUCSVLine(line string) [6]string {
	raw := strings.ReplaceAll(strings.TrimSpace(line), " ", "")
	parts := strings.Split(raw, ",")
	var cols [6]string
	for i := 0; i < 6 && i < len(parts); i++ {
		cols[i] = parts[i]
	}
	return cols
}

type dailyWriter struct {
	mu     sync.Mutex
	dir    string
	prefix string
	ext    string
	header string
	curDay string
	file   *os.File
}

func (w *dailyWriter) appendLine(now time.Time, line string) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	d := now.Format("20060102")
	if w.file == nil || w.curDay != d {
		if w.file != nil {
			_ = w.file.Close()
			w.file = nil
		}
		path := filepath.Join(w.dir, fmt.Sprintf("%s-%s.%s", w.prefix, d, w.ext))
		existed := false
		if st, err := os.Stat(path); err == nil && st.Size() > 0 {
			existed = true
		}
		f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o644)
		if err != nil {
			return err
		}
		w.file = f
		w.curDay = d
		if !existed && w.header != "" {
			if _, err := io.WriteString(w.file, w.header+"\n"); err != nil {
				return err
			}
		}
	}
	if _, err := io.WriteString(w.file, line+"\n"); err != nil {
		return err
	}
	return w.file.Sync()
}

func (w *dailyWriter) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.file == nil {
		return nil
	}
	err := w.file.Close()
	w.file = nil
	return err
}

func sleepContext(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

func startGPUFollower(ctx context.Context, g *gpuState, gpuIndex string, intervalMs int) {
	if intervalMs < 200 {
		intervalMs = 200
	}
	go func() {
		for {
			if ctx.Err() != nil {
				return
			}
			args := []string{
				"--query-gpu=" + gpuQuery,
				"--format=csv,noheader,nounits",
				"-lms", strconv.Itoa(intervalMs),
			}
			if gpuIndex != "" {
				args = append([]string{"-i", gpuIndex}, args...)
			}
			cmd := exec.CommandContext(ctx, "nvidia-smi", args...)
			stdout, err := cmd.StdoutPipe()
			if err == nil && cmd.Start() == nil {
				sc := bufio.NewScanner(stdout)
				for sc.Scan() {
					g.set(parseGPUCSVLine(sc.Text()), time.Now())
				}
				_ = cmd.Wait()
			}
			if !sleepContext(ctx, 5*time.Second) {
				return
			}
		}
	}()
}

func startKernelFollower(ctx context.Context, kw *dailyWriter) {
	go func() {
		for {
			if ctx.Err() != nil {
				return
			}
			cmd := exec.CommandContext(ctx, "journalctl", "-k", "-f", "-n", "0", "-o", "short-iso-precise", "--no-pager")
			stdout, err := cmd.StdoutPipe()
			if err == nil && cmd.Start() == nil {
				sc := bufio.NewScanner(stdout)
				buf := make([]byte, 0, 64*1024)
				sc.Buffer(buf, 512*1024)
				for sc.Scan() {
					_ = kw.appendLine(time.Now(), sc.Text())
				}
				_ = cmd.Wait()
			} else if err != nil && ctx.Err() == nil {
				_ = kw.appendLine(time.Now(), fmt.Sprintf("follower error: %v", err))
			}
			if !sleepContext(ctx, 5*time.Second) {
				return
			}
		}
	}()
}

func parseMeminfo(r io.Reader) (memAvail, swapFree string) {
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "MemAvailable:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				memAvail = fields[1]
			}
		} else if strings.HasPrefix(line, "SwapFree:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				swapFree = fields[1]
			}
		}
		if memAvail != "" && swapFree != "" {
			break
		}
	}
	return memAvail, swapFree
}

func readMeminfo(path string) (memAvail, swapFree string) {
	f, err := os.Open(path)
	if err != nil {
		return "", ""
	}
	defer f.Close()
	return parseMeminfo(f)
}

func readZoneMax(zonePaths []string) string {
	best := -1.0
	for _, p := range zonePaths {
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		v, err := strconv.Atoi(strings.TrimSpace(string(b)))
		if err != nil {
			continue
		}
		c := float64(v) / 1000.0
		if best < 0 || c > best {
			best = c
		}
	}
	if best < 0 {
		return ""
	}
	return fmt.Sprintf("%.1f", best)
}

func parseCPUTimes(r io.Reader) (total, idle uint64) {
	sc := bufio.NewScanner(r)
	if !sc.Scan() {
		return 0, 0
	}
	fields := strings.Fields(sc.Text())
	if len(fields) < 5 {
		return 0, 0
	}
	var vals []uint64
	for _, s := range fields[1:] {
		v, _ := strconv.ParseUint(s, 10, 64)
		vals = append(vals, v)
		total += v
	}
	idle = vals[3]
	if len(vals) > 4 {
		idle += vals[4]
	}
	return total, idle
}

func readCPUTimes(path string) (total, idle uint64) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0
	}
	defer f.Close()
	return parseCPUTimes(f)
}

func parsePSI(raw, which string) string {
	for _, line := range strings.Split(raw, "\n") {
		if strings.HasPrefix(line, which+" ") || line == which {
			for _, tok := range strings.Fields(line) {
				if strings.HasPrefix(tok, "avg10=") {
					return strings.TrimPrefix(tok, "avg10=")
				}
			}
		}
	}
	return ""
}

func readPSI(pressureDir, kind, which string) string {
	b, err := os.ReadFile(filepath.Join(pressureDir, kind))
	if err != nil {
		return ""
	}
	return parsePSI(string(b), which)
}

func readFirstField(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	fields := strings.Fields(string(b))
	if len(fields) == 0 {
		return ""
	}
	return fields[0]
}

func jsonFloat(m map[string]any, keys ...string) (float64, bool) {
	for _, k := range keys {
		if v, ok := m[k].(float64); ok {
			return v, true
		}
	}
	return 0, false
}

// parseEngineMetrics extracts (running, queued) counts from either JSON or
// Prometheus text exposition payloads emitted by common LLM inference servers.
func parseEngineMetrics(raw []byte) (string, string, bool) {
	var obj map[string]any
	if json.Unmarshal(raw, &obj) == nil {
		if live, ok := obj["live"].(map[string]any); ok {
			running := 0
			queued := 0
			if slots, ok := live["slots"].(map[string]any); ok {
				if a, ok := slots["active"].(float64); ok {
					running = int(a)
				}
			}
			if q, ok := live["queue_depth"].(float64); ok {
				queued = int(q)
			}
			return strconv.Itoa(running), strconv.Itoa(queued), true
		}
		r, rOK := jsonFloat(obj, "running", "active", "num_requests_running", "requests_processing")
		q, qOK := jsonFloat(obj, "queued", "waiting", "queue_depth", "num_requests_waiting", "requests_deferred")
		if rOK || qOK {
			return strconv.Itoa(int(r)), strconv.Itoa(int(q)), true
		}
	}

	var runSum, queueSum float64
	var runSeen, queueSeen bool
	sc := bufio.NewScanner(strings.NewReader(string(raw)))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		metric := fields[0]
		if idx := strings.IndexByte(metric, '{'); idx >= 0 {
			metric = metric[:idx]
		}
		val, err := strconv.ParseFloat(fields[len(fields)-1], 64)
		if err != nil || math.IsNaN(val) || math.IsInf(val, 0) {
			continue
		}
		switch metric {
		case "vllm:num_requests_running", "sglang:num_running_reqs", "llamacpp:requests_processing":
			runSum += val
			runSeen = true
		case "vllm:num_requests_waiting", "sglang:num_queue_reqs", "llamacpp:requests_deferred":
			queueSum += val
			queueSeen = true
		}
	}
	if runSeen || queueSeen {
		return strconv.Itoa(int(math.Round(runSum))), strconv.Itoa(int(math.Round(queueSum))), true
	}
	return "", "", false
}

func queryEngine(client *http.Client, url string) (string, string) {
	if strings.TrimSpace(url) == "" {
		return "", ""
	}
	resp, err := client.Get(url)
	if err != nil {
		return "ERR", "ERR"
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "ERR", "ERR"
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if err != nil {
		return "ERR", "ERR"
	}
	if running, queued, ok := parseEngineMetrics(raw); ok {
		return running, queued
	}
	return "ERR", "ERR"
}

type schedTracker struct {
	procRoot string
	prefixes []string
	pid      string
	at       time.Time
}

func (s *schedTracker) matchesComm(comm string) bool {
	for _, p := range s.prefixes {
		if strings.HasPrefix(comm, p) {
			return true
		}
	}
	return false
}

func (s *schedTracker) read(now time.Time) (string, string) {
	if len(s.prefixes) == 0 {
		return "none", ""
	}
	root := s.procRoot
	if root == "" {
		root = "/proc"
	}
	if s.pid == "" || now.Sub(s.at) > 60*time.Second {
		s.pid = ""
		s.at = now
		entries, _ := os.ReadDir(root)
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			name := e.Name()
			if len(name) == 0 || name[0] < '0' || name[0] > '9' {
				continue
			}
			b, err := os.ReadFile(filepath.Join(root, name, "comm"))
			if err != nil {
				continue
			}
			comm := strings.TrimSpace(string(b))
			if s.matchesComm(comm) {
				s.pid = name
				break
			}
		}
	}
	if s.pid == "" {
		return "none", ""
	}
	statBytes, err := os.ReadFile(filepath.Join(root, s.pid, "stat"))
	if err != nil {
		s.pid = ""
		return "gone", ""
	}
	statStr := string(statBytes)
	rp := strings.LastIndexByte(statStr, ')')
	if rp < 0 || rp+2 >= len(statStr) {
		return "?", ""
	}
	stFields := strings.Fields(statStr[rp+1:])
	st := "?"
	if len(stFields) > 0 {
		st = stFields[0]
	}
	wcBytes, _ := os.ReadFile(filepath.Join(root, s.pid, "wchan"))
	wc := strings.TrimSpace(string(wcBytes))
	if wc == "0" {
		wc = ""
	}
	return st, wc
}

func isCrashlogFile(name string) bool {
	return (strings.HasPrefix(name, "vitals-") && strings.HasSuffix(name, ".tsv")) ||
		(strings.HasPrefix(name, "kernel-") && strings.HasSuffix(name, ".log"))
}

func pruneOld(dir string, keepDays int, now time.Time) {
	if keepDays < 1 {
		return
	}
	cutoff := now.Add(-time.Duration(keepDays) * 24 * time.Hour)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, e := range entries {
		if !isCrashlogFile(e.Name()) {
			continue
		}
		info, err := e.Info()
		if err != nil || info.IsDir() {
			continue
		}
		if info.ModTime().Before(cutoff) {
			_ = os.Remove(filepath.Join(dir, e.Name()))
		}
	}
}

func parseBootTime(r io.Reader) (int64, error) {
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "btime ") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				btime, err := strconv.ParseInt(fields[1], 10, 64)
				if err != nil {
					return 0, fmt.Errorf("parse btime: %w", err)
				}
				return btime, nil
			}
		}
	}
	if err := sc.Err(); err != nil {
		return 0, err
	}
	return 0, errors.New("btime not found in /proc/stat")
}

func readBootTime(procStatPath string) (int64, error) {
	f, err := os.Open(procStatPath)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	return parseBootTime(f)
}

func collectPreBootLines(dir, pattern, bootISO string, limit int) ([]string, error) {
	matches, err := filepath.Glob(filepath.Join(dir, pattern))
	if err != nil {
		return nil, err
	}
	sort.Strings(matches)
	var before []string
	for _, p := range matches {
		f, err := os.Open(p)
		if err != nil {
			continue
		}
		sc := bufio.NewScanner(f)
		buf := make([]byte, 0, 64*1024)
		sc.Buffer(buf, 512*1024)
		for sc.Scan() {
			l := sc.Text()
			if len(l) >= 19 && l[0] >= '0' && l[0] <= '9' && l[:19] < bootISO {
				before = append(before, l)
			}
		}
		_ = f.Close()
		if limit > 0 && len(before) > limit {
			before = before[len(before)-limit:]
		}
	}
	return before, nil
}

func runLast(dir, procStatPath string, limit int, out io.Writer) error {
	btime, err := readBootTime(procStatPath)
	if err != nil {
		return fmt.Errorf("read %s: %w", procStatPath, err)
	}
	boot := time.Unix(btime, 0).Format("2006-01-02T15:04:05")
	fmt.Fprintf(out, "current boot began %s\n", boot)
	for _, pat := range []string{"vitals-*.tsv", "kernel-*.log"} {
		before, err := collectPreBootLines(dir, pat, boot, limit)
		if err != nil {
			return err
		}
		fmt.Fprintf(out, "\n== last %s lines before the boot\n%s\n", pat, strings.Join(before, "\n"))
	}
	return nil
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "Usage:")
	fmt.Fprintln(w, "  gpu-crashlog [flags]          Run the 1 Hz fsync flight recorder daemon")
	fmt.Fprintln(w, "  gpu-crashlog last [flags]     Print final vitals and kernel lines recorded before current boot")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Flags (override CRASHLOG_* environment variables):")
	fmt.Fprintln(w, "  --dir <path>           Log directory (default: /var/log/gpu-crashlog as root, ~/.local/state/gpu-crashlog otherwise)")
	fmt.Fprintln(w, "  --tick <sec>           Sampling interval in seconds, >= 0.2 (default: 1.0)")
	fmt.Fprintln(w, "  --keep-days <n>        Retention window in days (default: 14)")
	fmt.Fprintln(w, "  --engine <url>         Optional inference engine metrics URL (default: empty/disabled)")
	fmt.Fprintln(w, "  --proc-names <csv>     Comma-separated /proc/<pid>/comm prefixes (default: vllm,sglang,llama-server,ollama)")
	fmt.Fprintln(w, "  --gpu-index <id>       Optional nvidia-smi GPU index or UUID")
	fmt.Fprintln(w, "  --lines <n>            Number of pre-boot lines per stream in 'last' mode (default: 12)")
}

func main() {
	subcmd, cfg, err := resolveConfig(os.Args[1:], os.Getenv, os.LookupEnv, os.Geteuid())
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			printUsage(os.Stdout)
			os.Exit(0)
		}
		fmt.Fprintf(os.Stderr, "gpu-crashlog: %v\n", err)
		printUsage(os.Stderr)
		os.Exit(2)
	}

	if subcmd == "last" {
		if err := runLast(cfg.Dir, "/proc/stat", cfg.LastLines, os.Stdout); err != nil {
			fmt.Fprintf(os.Stderr, "gpu-crashlog: %v\n", err)
			os.Exit(1)
		}
		os.Exit(0)
	}

	if err := os.MkdirAll(cfg.Dir, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "mkdir %s: %v\n", cfg.Dir, err)
		os.Exit(1)
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	vitalsW := &dailyWriter{dir: cfg.Dir, prefix: "vitals", ext: "tsv", header: tsvHead}
	kernelW := &dailyWriter{dir: cfg.Dir, prefix: "kernel", ext: "log"}
	defer vitalsW.Close()
	defer kernelW.Close()

	tickDur := time.Duration(cfg.TickSec * float64(time.Second))
	staleAfter := 3 * tickDur
	if staleAfter < 3*time.Second {
		staleAfter = 3 * time.Second
	}

	gpu := &gpuState{staleAfter: staleAfter}
	startGPUFollower(ctx, gpu, cfg.GPUIndex, int(cfg.TickSec*1000))
	startKernelFollower(ctx, kernelW)

	bootIDBytes, _ := os.ReadFile("/proc/sys/kernel/random/boot_id")
	bootID := strings.TrimSpace(string(bootIDBytes))
	zonePaths, _ := filepath.Glob("/sys/class/thermal/thermal_zone*/temp")
	httpClient := &http.Client{Timeout: 500 * time.Millisecond}

	prevTot, prevIdle := readCPUTimes("/proc/stat")
	tracker := &schedTracker{
		procRoot: "/proc",
		prefixes: cfg.ProcNames,
	}
	var lastPrune time.Time
	engRun, engQ := "", ""
	started := false

	for n := 0; ctx.Err() == nil; n++ {
		t0 := time.Now()
		if !started {
			startLine := fmt.Sprintf("# START %s boot_id=%s pid=%d tick=%.2gs",
				t0.Format("2006-01-02T15:04:05"), bootID, os.Getpid(), cfg.TickSec)
			_ = vitalsW.appendLine(t0, startLine)
			started = true
		}

		curTot, curIdle := readCPUTimes("/proc/stat")
		dt := curTot - prevTot
		di := curIdle - prevIdle
		prevTot, prevIdle = curTot, curIdle
		busy := ""
		if dt > 0 {
			busy = fmt.Sprintf("%.0f", 100.0*float64(dt-di)/float64(dt))
		}

		g := gpu.get(t0)
		var er, eq string
		if cfg.EngineURL != "" && n%5 == 0 {
			engRun, engQ = queryEngine(httpClient, cfg.EngineURL)
			er, eq = engRun, engQ
		}
		memAvail, swapFree := readMeminfo("/proc/meminfo")
		st, wc := tracker.read(t0)
		row := formatVitalsRow(VitalsSample{
			ISOTime:    t0.Format("2006-01-02T15:04:05"),
			UptimeSec:  readFirstField("/proc/uptime"),
			GPU:        g,
			ZoneMaxC:   readZoneMax(zonePaths),
			CPUBusyPct: busy,
			MemAvailKB: memAvail,
			SwapFreeKB: swapFree,
			PSIMemSome: readPSI("/proc/pressure", "memory", "some"),
			PSIMemFull: readPSI("/proc/pressure", "memory", "full"),
			PSICPUSome: readPSI("/proc/pressure", "cpu", "some"),
			PSIIOFull:  readPSI("/proc/pressure", "io", "full"),
			Load1:      readFirstField("/proc/loadavg"),
			EngRunning: er,
			EngQueued:  eq,
			SchedState: st,
			SchedWchan: wc,
		})
		_ = vitalsW.appendLine(t0, row)

		if lastPrune.IsZero() || t0.Sub(lastPrune) > time.Hour {
			pruneOld(cfg.Dir, cfg.KeepDays, t0)
			lastPrune = t0
		}

		sleepFor := tickDur - time.Since(t0)
		if sleepFor < 200*time.Millisecond {
			sleepFor = 200 * time.Millisecond
		}
		if !sleepContext(ctx, sleepFor) {
			break
		}
	}
}
