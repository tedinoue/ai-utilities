package main

import (
	"bufio"
	"crypto/rand"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

//go:embed index.html
var indexHTML string

const studioVersion = "1.6.0"

type RenderDefaults struct {
	Sampler       string  `json:"sampler"`
	ABC           bool    `json:"abc"`
	Hissyfilter   float64 `json:"hissyfilter"`
	Language      string  `json:"language,omitempty"`
	TimeSignature string  `json:"timesignature,omitempty"`
	Duration      float64 `json:"duration,omitempty"`
	MaxOutroSec   float64 `json:"max_outro_sec"`
	Artist        string  `json:"artist,omitempty"`
}

type SyncLine struct {
	Idx   int     `json:"idx"`
	Text  string  `json:"text"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

type TrackMeta struct {
	ID          string     `json:"id"`
	Title       string     `json:"title"`
	Artist      string     `json:"artist,omitempty"`
	Style       string     `json:"style"`
	Lyrics      string     `json:"lyrics"`
	Engine      string     `json:"engine"`
	ABC         bool       `json:"abc"`
	Seed        int        `json:"seed,omitempty"`
	DurationSec float64    `json:"duration_sec"`
	CreatedAt   string     `json:"created_at"`
	AudioURL    string     `json:"audio_url"`
	VideoURL    string     `json:"video_url,omitempty"`
	HasScore    bool       `json:"has_score,omitempty"`
	Starred     bool       `json:"starred,omitempty"`
	SizeMB      float64    `json:"size_mb"`
	Sync        []SyncLine `json:"sync,omitempty"`
}

type Job struct {
	ID                string   `json:"id"`
	Title             string   `json:"title"`
	Artist            string   `json:"artist,omitempty"`
	Engine            string   `json:"engine"` // ace | groova
	Style             string   `json:"style"`
	Lyrics            string   `json:"lyrics"`
	ABC               bool     `json:"abc"`
	ScoreFrom         string   `json:"score_from,omitempty"`
	StyleFrom         string   `json:"style_from,omitempty"`
	ClipID            string   `json:"clip_id,omitempty"`
	ClipMode          string   `json:"clip_mode,omitempty"` // extend | rerender
	ClipAt            float64  `json:"clip_at,omitempty"`
	Seed              int      `json:"seed"`
	Duration          float64  `json:"duration"`
	BPM               float64  `json:"bpm,omitempty"`
	KeyScale          string   `json:"keyscale,omitempty"`
	TimeSignature     string   `json:"timesignature,omitempty"`
	Language          string   `json:"language,omitempty"`
	Sampler           string   `json:"sampler,omitempty"`
	Hissyfilter       float64  `json:"hissyfilter,omitempty"`
	ScoreSemitones    int      `json:"score_semitones,omitempty"`
	ScoreOctaves      int      `json:"score_octaves,omitempty"`
	ScoreBPM          float64  `json:"score_bpm,omitempty"`
	ScoreSpeed        float64  `json:"score_speed,omitempty"`
	ScoreChords       *bool    `json:"score_chords,omitempty"`
	ScoreInstrumental bool     `json:"score_instrumental,omitempty"`
	Status            string   `json:"status"` // queued | running | done | error
	Stage             string   `json:"stage"`
	Progress          int      `json:"progress"` // 0..100
	StartedAt         string   `json:"started_at"`
	ElapsedS          float64  `json:"elapsed_s"`
	Logs              []string `json:"logs"`
	Error             string   `json:"error,omitempty"`
	TrackID           string   `json:"track_id,omitempty"`
	started           time.Time
}

type Config struct {
	MusicDir        string
	DefaultEngine   string // ace | groova
	IdleUnload      time.Duration
	AcePython       string
	AceModels      string
	AceLMBackend   string
	AceBits        string
	AceLMSubdir    string
	GroovaPython   string
	GroovaModels   string
	GroovaRepo      string
	GroovaScript    string
	SheetSagePython string
	SheetSageRunner string
	WhisperXPython  string
	VideoPython    string
	ScriptsDir     string
}

type residentAce struct {
	cmd      *exec.Cmd
	stdin    io.WriteCloser
	stdout   *bufio.Scanner
	lastUsed time.Time
}

type Studio struct {
	cfg Config

	mu              sync.Mutex
	jobs            []*Job
	jobQueue        chan *Job
	exporting       map[string]bool
	busy            bool
	activeJob       *Job
	activeEstTokens float64

	workerMu sync.Mutex
	ace      *residentAce
	syncMu   sync.Mutex
}

func NewStudio(cfg Config) *Studio {
	s := &Studio{
		cfg:       cfg,
		jobQueue:  make(chan *Job, 32),
		exporting: map[string]bool{},
	}
	go s.worker()
	if cfg.IdleUnload > 0 {
		go s.idleWatchdog()
	}
	return s
}

func (s *Studio) idleWatchdog() {
	t := time.NewTicker(30 * time.Second)
	defer t.Stop()
	for range t.C {
		s.mu.Lock()
		busy := s.busy
		s.mu.Unlock()
		if busy {
			continue
		}
		s.workerMu.Lock()
		shouldUnload := s.ace != nil && time.Since(s.ace.lastUsed) >= s.cfg.IdleUnload
		s.workerMu.Unlock()
		if shouldUnload {
			fmt.Fprintf(os.Stderr, "[spark-music-studio] idle %v — flushing ACE Music v1 Flash from GPU (0 GB VRAM)\n", s.cfg.IdleUnload)
			s.unloadAceWorker()
		}
	}
}

func (s *Studio) isWarm() bool {
	s.workerMu.Lock()
	defer s.workerMu.Unlock()
	return s.ace != nil
}

func (s *Studio) unloadAceWorker() {
	s.workerMu.Lock()
	w := s.ace
	s.ace = nil
	s.workerMu.Unlock()
	if w == nil {
		return
	}
	_ = w.stdin.Close()
	done := make(chan error, 1)
	go func() { done <- w.cmd.Wait() }()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		_ = w.cmd.Process.Kill()
		<-done
	}
}

func (s *Studio) ensureAceWorker() (*residentAce, error) {
	s.workerMu.Lock()
	defer s.workerMu.Unlock()
	if s.ace != nil {
		return s.ace, nil
	}
	workerScript := s.resolveScript("ace_worker.py")
	if workerScript == "" {
		return nil, fmt.Errorf("ace_worker.py not found")
	}
	args := []string{
		workerScript,
		"--backend", "pytorch",
		"--lm-backend", s.cfg.AceLMBackend,
		"--models", s.cfg.AceModels,
		"--target", filepath.Join(s.cfg.AceModels, s.cfg.AceLMSubdir),
		"--dit", filepath.Join(s.cfg.AceModels, "dit"),
		"--decoder", filepath.Join(s.cfg.AceModels, "decoder"),
	}
	if s.cfg.AceBits != "" && s.cfg.AceBits != "0" {
		args = append(args, "--bits", s.cfg.AceBits)
	}
	cmd := exec.Command(s.cfg.AcePython, args...)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	stderrPipe, err := cmd.StderrPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	readyCh := make(chan bool, 1)
	go func() {
		sc := bufio.NewScanner(stderrPipe)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		signaled := false
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			if !signaled && strings.Contains(line, "ACE_WORKER_READY") {
				signaled = true
				readyCh <- true
				continue
			}
			s.mu.Lock()
			if s.activeJob != nil {
				s.ingestProgressLineLocked(s.activeJob, line, &s.activeEstTokens)
			}
			s.mu.Unlock()
		}
		if !signaled {
			readyCh <- false
		}
	}()
	if ok := <-readyCh; !ok {
		_ = cmd.Wait()
		return nil, fmt.Errorf("ace_worker exited before becoming ready")
	}
	stdoutSc := bufio.NewScanner(stdoutPipe)
	stdoutSc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	w := &residentAce{cmd: cmd, stdin: stdin, stdout: stdoutSc, lastUsed: time.Now()}
	s.ace = w
	return w, nil
}

func (s *Studio) ingestProgressLineLocked(job *Job, line string, estTokens *float64) {
	job.ElapsedS = time.Since(job.started).Seconds()
	setProg := func(p int) {
		if p > job.Progress && p <= 99 {
			job.Progress = p
		}
	}
	if m := reTokBudget.FindStringSubmatch(line); len(m) == 2 {
		var n float64
		if _, err := fmt.Sscanf(m[1], "%f", &n); err == nil && n > 50 {
			*estTokens = n
		}
	} else if m := rePlanDur.FindStringSubmatch(line); len(m) == 2 {
		var sec float64
		if _, err := fmt.Sscanf(m[1], "%f", &sec); err == nil && sec >= 10 {
			*estTokens = sec * 25.0
		}
	}
	switch {
	case strings.Contains(line, "Encoding audio clip"):
		job.Stage = "Encoding audio clip (MS2 + tokenizer)..."
		setProg(10)
	case strings.Contains(line, "Extending song"):
		job.Stage = line
		setProg(16)
	case strings.Contains(line, "Re-rendering audio"):
		job.Stage = "Re-rendering audio from clip tokens..."
		setProg(20)
	case strings.Contains(line, "language model ready:"):
		job.Stage = "Language model ready..."
		setProg(14)
	case strings.Contains(line, "stage plan:"):
		job.Stage = "Planning song structure..."
		setProg(18)
	case strings.Contains(line, "stage abc:") || strings.Contains(line, "| abc:"):
		job.Stage = "Composing ABC musical score..."
		setProg(24)
	case strings.Contains(line, "| music:"):
		if m := reMusicToks.FindStringSubmatch(line); len(m) == 2 {
			var cur float64
			_, _ = fmt.Sscanf(m[1], "%f", &cur)
			frac := cur / *estTokens
			if frac > 1.0 {
				frac = 1.0
			}
			setProg(28 + int(frac*42.0))
			job.Stage = fmt.Sprintf("Generating music tokens (%.0f / ~%.0f)...", cur, *estTokens)
		} else {
			job.Stage = "Generating music tokens..."
			setProg(35)
		}
	case strings.Contains(line, "DiT condition encoded"):
		job.Stage = "Encoding DiT conditioning..."
		setProg(72)
	case strings.Contains(line, "DiT window"):
		job.Stage = "Rendering 48 kHz stereo audio..."
		if m := reDitWin.FindStringSubmatch(line); len(m) == 2 {
			var endF float64
			_, _ = fmt.Sscanf(m[1], "%f", &endF)
			frac := endF / *estTokens
			if frac > 1.0 {
				frac = 1.0
			}
			setProg(74 + int(frac*16.0))
		} else {
			setProg(80)
		}
	case strings.Contains(line, "decoder window"):
		setProg(88)
	case strings.Contains(line, "saved "):
		job.Stage = "Finalizing WAV..."
		setProg(94)
	}
	job.Logs = append(job.Logs, line)
	if len(job.Logs) > 30 {
		job.Logs = job.Logs[len(job.Logs)-30:]
	}
}

func (s *Studio) worker() {
	for job := range s.jobQueue {
		s.runJob(job)
	}
}

var (
	slugRe      = regexp.MustCompile(`[^a-z0-9]+`)
	reMusicToks = regexp.MustCompile(`music:\s+(\d+)\s+tokens`)
	reTokBudget = regexp.MustCompile(`(\d+)\s+tokens to generate`)
	rePlanDur   = regexp.MustCompile(`plan:.*?(\d+)\s*s\b`)
	reDitWin    = regexp.MustCompile(`DiT window\s+\d+-(\d+)`)
)

func makeSlug(title string) string {
	s := strings.Trim(slugRe.ReplaceAllString(strings.ToLower(strings.TrimSpace(title)), "_"), "_")
	if s == "" {
		s = "track"
	}
	if len(s) > 36 {
		s = s[:36]
	}
	return fmt.Sprintf("studio_%s_%s", time.Now().Format("20060102_150405"), s)
}

func wavDuration(path string) (float64, float64) {
	st, err := os.Stat(path)
	if err != nil {
		return 0, 0
	}
	sizeMB := float64(st.Size()) / (1024 * 1024)
	f, err := os.Open(path)
	if err != nil {
		return 0, sizeMB
	}
	defer f.Close()
	hdr := make([]byte, 44)
	if _, err := io.ReadFull(f, hdr); err != nil {
		return 0, sizeMB
	}
	if string(hdr[0:4]) != "RIFF" || string(hdr[8:12]) != "WAVE" {
		return 0, sizeMB
	}
	byteRate := binary.LittleEndian.Uint32(hdr[28:32])
	if byteRate == 0 {
		return 0, sizeMB
	}
	dataBytes := float64(st.Size() - 44)
	if dataBytes < 0 {
		dataBytes = 0
	}
	return dataBytes / float64(byteRate), sizeMB
}

func (s *Studio) resolveScript(name string) string {
	candidates := []string{}
	if s.cfg.ScriptsDir != "" {
		candidates = append(candidates, filepath.Join(s.cfg.ScriptsDir, name))
	}
	if exe, err := os.Executable(); err == nil {
		candidates = append(candidates, filepath.Join(filepath.Dir(exe), name))
	}
	if wd, err := os.Getwd(); err == nil {
		candidates = append(candidates, filepath.Join(wd, name))
	}
	for _, p := range candidates {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

func (s *Studio) resolveGroovaScript() string {
	if s.cfg.GroovaScript != "" {
		if st, err := os.Stat(s.cfg.GroovaScript); err == nil && !st.IsDir() {
			return s.cfg.GroovaScript
		}
		return ""
	}
	candidates := []string{}
	if exe, err := os.Executable(); err == nil {
		d := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Join(d, "run_groova_fp8.py"),
			filepath.Join(d, "..", "groova-dit-fp8", "run_groova_fp8.py"),
		)
	}
	if wd, err := os.Getwd(); err == nil {
		candidates = append(candidates,
			filepath.Join(wd, "run_groova_fp8.py"),
			filepath.Join(wd, "..", "groova-dit-fp8", "run_groova_fp8.py"),
		)
	}
	for _, p := range candidates {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

func (s *Studio) runJob(job *Job) {
	eng := job.Engine
	if eng == "" {
		eng = s.cfg.DefaultEngine
	}
	if eng == "" {
		eng = "ace"
	}
	if eng == "groova" {
		s.unloadAceWorker()
		s.runGroovaJob(job)
		return
	}
	s.mu.Lock()
	s.busy = true
	s.activeJob = job
	s.activeEstTokens = 2500.0
	if job.Duration > 0 {
		s.activeEstTokens = job.Duration * 25.0
	}
	job.Status = "running"
	if s.isWarm() {
		job.Stage = "Starting on warm GPU..."
	} else {
		job.Stage = "Loading ACE Music v1 Flash..."
	}
	job.Progress = 4
	job.started = time.Now()
	job.StartedAt = job.started.Format("15:04:05")
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		s.busy = false
		s.activeJob = nil
		s.mu.Unlock()
	}()

	folder := makeSlug(job.Title)
	outDir := filepath.Join(s.cfg.MusicDir, folder)
	_ = os.MkdirAll(outDir, 0o755)

	var args []string
	if job.ClipID != "" {
		clipPath := filepath.Join(s.cfg.MusicDir, "_clips", job.ClipID+".wav")
		if _, err := os.Stat(clipPath); err != nil {
			alt := filepath.Join(s.cfg.MusicDir, job.ClipID, "song.wav")
			if _, err2 := os.Stat(alt); err2 == nil {
				clipPath = alt
			} else {
				s.failJob(job, "audio clip not found: "+job.ClipID)
				return
			}
		}
		mode := job.ClipMode
		if mode == "" {
			mode = "cover"
		}
		if mode == "cover" {
			abcCacheDir := filepath.Join(s.cfg.MusicDir, "_clips", ".abc_cache")
			_ = os.MkdirAll(abcCacheDir, 0o755)
			cachedABC := filepath.Join(abcCacheDir, job.ClipID+".abc")
			scorePath := filepath.Join(outDir, "score.abc")
			if sb, err := os.ReadFile(cachedABC); err == nil && len(strings.TrimSpace(string(sb))) > 0 {
				_ = os.WriteFile(scorePath, sb, 0o644)
			} else {
				if s.cfg.SheetSagePython == "" || s.cfg.SheetSageRunner == "" {
					s.failJob(job, "SheetSage2 not configured (pass --sheetsage-python and --sheetsage-runner)")
					return
				}
				s.mu.Lock()
				job.Stage = "Transcribing clip to ABC score (SheetSage2)..."
				job.Progress = 10
				s.mu.Unlock()
				home, _ := os.UserHomeDir()
				ssRoot := filepath.Join(s.cfg.AceModels, "sheetsage2")
				ssOut := filepath.Join(outDir, "_sheetsage")
				ssRes := filepath.Join(outDir, "_sheetsage_res.json")
				_ = os.MkdirAll(ssOut, 0o755)
				scmd := exec.Command(s.cfg.SheetSagePython, s.cfg.SheetSageRunner, "--root", ssRoot, "--audio", clipPath, "--out", ssOut, "--result", ssRes)
				scmd.Env = append(os.Environ(), "HF_MODULES_CACHE="+filepath.Join(home, ".cache", "sheetsage2_hf_modules"))
				if outBytes, err := scmd.CombinedOutput(); err != nil {
					s.failJob(job, fmt.Sprintf("SheetSage2 transcription failed: %v: %s", err, strings.TrimSpace(string(outBytes))))
					return
				}
				rb, err := os.ReadFile(ssRes)
				if err != nil {
					s.failJob(job, "SheetSage2 produced no result json")
					return
				}
				var parsed struct {
					ABC      string `json:"abc"`
					ABCError string `json:"abc_error"`
				}
				if err := json.Unmarshal(rb, &parsed); err != nil || strings.TrimSpace(parsed.ABC) == "" {
					s.failJob(job, "SheetSage2 returned empty ABC score: "+parsed.ABCError)
					return
				}
				abcBytes := []byte(strings.TrimSpace(parsed.ABC) + "\n")
				_ = os.WriteFile(cachedABC, abcBytes, 0o644)
				_ = os.WriteFile(scorePath, abcBytes, 0o644)
				_ = os.RemoveAll(ssOut)
				_ = os.Remove(ssRes)
			}
			args = []string{
				"-m", "acemusic.generate",
				"--backend", "pytorch",
				"--lm-backend", s.cfg.AceLMBackend,
				"--target", filepath.Join(s.cfg.AceModels, s.cfg.AceLMSubdir),
				"--dit", filepath.Join(s.cfg.AceModels, "dit"),
				"--decoder", filepath.Join(s.cfg.AceModels, "decoder"),
				"--score", scorePath,
				"--out", outDir,
				"--caption", job.Style,
				"--lyrics", job.Lyrics,
			}
			if s.cfg.AceBits != "" && s.cfg.AceBits != "0" {
				args = append(args, "--bits", s.cfg.AceBits)
			}
		} else {
			clipScript := s.resolveScript("clip_remix.py")
			if clipScript == "" {
				s.failJob(job, "clip_remix.py not found next to binary or in --scripts-dir")
				return
			}
			if mode != "rerender" {
				mode = "extend"
			}
			args = []string{
				clipScript,
				"--backend", "pytorch",
				"--lm-backend", s.cfg.AceLMBackend,
				"--models", s.cfg.AceModels,
				"--target", filepath.Join(s.cfg.AceModels, s.cfg.AceLMSubdir),
				"--dit", filepath.Join(s.cfg.AceModels, "dit"),
				"--decoder", filepath.Join(s.cfg.AceModels, "decoder"),
				"--audio", clipPath,
				"--mode", mode,
				"--out", outDir,
				"--caption", job.Style,
				"--lyrics", job.Lyrics,
			}
			if s.cfg.AceBits != "" && s.cfg.AceBits != "0" {
				args = append(args, "--bits", s.cfg.AceBits)
			}
			if mode == "extend" && job.ClipAt > 0 {
				args = append(args, "--at", fmt.Sprintf("%.2f", job.ClipAt))
			}
		}
	} else {
		// Use resident ACE worker when --idle-unload > 0 and ace_worker.py is available
		scorePath := ""
		if job.ScoreFrom != "" {
			cand := filepath.Join(s.cfg.MusicDir, job.ScoreFrom, "score.abc")
			if _, err := os.Stat(cand); err == nil {
				scorePath = cand
			}
		}
		if s.cfg.IdleUnload > 0 && s.resolveScript("ace_worker.py") != "" {
			w, err := s.ensureAceWorker()
			if err != nil {
				s.failJob(job, "failed to start resident ACE worker: "+err.Error())
				return
			}
			styleRefWav := ""
			if job.StyleFrom != "" {
				cand := filepath.Join(s.cfg.MusicDir, job.StyleFrom, "song.wav")
				if _, err := os.Stat(cand); err == nil {
					styleRefWav = cand
				} else {
					s.failJob(job, "style reference track not found: "+job.StyleFrom)
					return
				}
			}
			reqObj := map[string]any{
				"out":      outDir,
				"caption":  job.Style,
				"lyrics":   job.Lyrics,
				"abc":      job.ABC,
				"score":    scorePath,
				"seed":     job.Seed,
				"duration": job.Duration,
			}
			if job.BPM > 0 {
				reqObj["bpm"] = job.BPM
			}
			if job.KeyScale != "" {
				reqObj["keyscale"] = job.KeyScale
			}
			if job.TimeSignature != "" {
				reqObj["timesignature"] = job.TimeSignature
			}
			if job.Language != "" {
				reqObj["language"] = job.Language
			}
			if job.Sampler != "" {
				reqObj["sampler"] = job.Sampler
			}
			if job.Hissyfilter > 0 {
				reqObj["hissyfilter"] = job.Hissyfilter
			}
			if scorePath != "" {
				if job.ScoreSemitones != 0 {
					reqObj["score_semitones"] = job.ScoreSemitones
				}
				if job.ScoreOctaves != 0 {
					reqObj["score_octaves"] = job.ScoreOctaves
				}
				if job.ScoreBPM > 0 {
					reqObj["score_bpm"] = job.ScoreBPM
				} else if job.ScoreSpeed > 0 && job.ScoreSpeed != 1.0 {
					reqObj["score_speed"] = job.ScoreSpeed
				}
				if job.ScoreChords != nil && !*job.ScoreChords {
					reqObj["score_chords"] = false
				}
				if job.ScoreInstrumental {
					reqObj["score_instrumental"] = true
				}
			}
			if styleRefWav != "" {
				reqObj["style_ref_wav"] = styleRefWav
			}
			rb, _ := json.Marshal(reqObj)
			if _, err := w.stdin.Write(append(rb, '\n')); err != nil {
				s.unloadAceWorker()
				s.failJob(job, "resident worker write failed: "+err.Error())
				return
			}
			if !w.stdout.Scan() {
				s.unloadAceWorker()
				s.failJob(job, "resident worker exited unexpectedly")
				return
			}
			s.workerMu.Lock()
			w.lastUsed = time.Now()
			s.workerMu.Unlock()
			var res struct {
				OK    bool   `json:"ok"`
				Error string `json:"error"`
			}
			if err := json.Unmarshal(w.stdout.Bytes(), &res); err != nil || !res.OK {
				msg := res.Error
				if msg == "" && err != nil {
					msg = err.Error()
				}
				s.failJob(job, "generation failed: "+msg)
				return
			}
			goto afterExec
		}
		args = []string{
			"-m", "acemusic.generate",
			"--backend", "pytorch",
			"--lm-backend", s.cfg.AceLMBackend,
			"--target", filepath.Join(s.cfg.AceModels, s.cfg.AceLMSubdir),
			"--dit", filepath.Join(s.cfg.AceModels, "dit"),
			"--decoder", filepath.Join(s.cfg.AceModels, "decoder"),
			"--out", outDir,
			"--caption", job.Style,
			"--lyrics", job.Lyrics,
		}
		if s.cfg.AceBits != "" && s.cfg.AceBits != "0" {
			args = append(args, "--bits", s.cfg.AceBits)
		}
		if scorePath != "" {
			args = append(args, "--score", scorePath)
		} else if job.ABC {
			args = append(args, "--abc")
		}
	}
	if job.Seed > 0 {
		args = append(args, "--seed", fmt.Sprintf("%d", job.Seed))
	}
	if job.Duration > 0 {
		args = append(args, "--duration", fmt.Sprintf("%.0f", job.Duration))
	}

	{
		cmd := exec.Command(s.cfg.AcePython, args...)
		pr, pw, err := os.Pipe()
		if err != nil {
			s.failJob(job, err.Error())
			return
		}
		cmd.Stdout = pw
		cmd.Stderr = pw

		if err := cmd.Start(); err != nil {
			pw.Close()
			pr.Close()
			s.failJob(job, err.Error())
			return
		}
		pw.Close()

		sc := bufio.NewScanner(pr)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			s.mu.Lock()
			s.ingestProgressLineLocked(job, line, &s.activeEstTokens)
			s.mu.Unlock()
		}
		pr.Close()

		if err := cmd.Wait(); err != nil {
			s.failJob(job, fmt.Sprintf("generation exited: %v", err))
			return
		}
	}
afterExec:

	dstWav := filepath.Join(outDir, "song.wav")
	if _, err := os.Stat(dstWav); err != nil {
		matches, _ := filepath.Glob(filepath.Join(outDir, "*", "music.wav"))
		if len(matches) == 0 {
			s.failJob(job, "no music.wav produced")
			return
		}
		sort.Strings(matches)
		srcWav := matches[len(matches)-1]
		if b, err := os.ReadFile(srcWav); err == nil {
			_ = os.WriteFile(dstWav, b, 0o644)
		}

		if job.ScoreFrom != "" {
			if sb, err := os.ReadFile(filepath.Join(s.cfg.MusicDir, job.ScoreFrom, "score.abc")); err == nil {
				_ = os.WriteFile(filepath.Join(outDir, "score.abc"), sb, 0o644)
			}
		} else {
			extractABCScore(filepath.Join(filepath.Dir(srcWav), "events.jsonl"), filepath.Join(outDir, "score.abc"))
		}
	}

	dur, sz := wavDuration(dstWav)
	meta := TrackMeta{
		ID:          folder,
		Title:       job.Title,
		Artist:      job.Artist,
		Style:       job.Style,
		Lyrics:      job.Lyrics,
		Engine:      "ACE Music v1 Flash",
		ABC:         job.ABC,
		Seed:        job.Seed,
		DurationSec: dur,
		CreatedAt:   time.Now().Format("2006-01-02 15:04"),
		AudioURL:    "/audio/" + folder + "/song.wav",
		SizeMB:      sz,
	}
	if mb, err := json.MarshalIndent(meta, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(outDir, "meta.json"), mb, 0o644)
	}

	// Non-blocking background lyric alignment (+ optional outro fade cap; prefers Parakeet-Turbo, falls back to WhisperX)
	if strings.TrimSpace(job.Lyrics) != "" {
		syncScript := s.resolveScript("sync_lyrics.py")
		syncPy := s.cfg.WhisperXPython
		if syncPy == "" || !fileExists(syncPy) {
			syncPy = "python3"
		}
		if syncScript != "" {
			maxOutro := s.loadDefaults().MaxOutroSec
			go func(py, script, dir string, outroCap float64) {
				s.syncMu.Lock()
				defer s.syncMu.Unlock()
				args := []string{script}
				if outroCap > 0 {
					args = append(args, "--max-outro", fmt.Sprintf("%.1f", outroCap))
				}
				args = append(args, dir)
				_ = exec.Command(py, args...).Run()
			}(syncPy, syncScript, outDir, maxOutro)
		}
	}

	s.mu.Lock()
	job.Status = "done"
	job.Stage = "Complete"
	job.Progress = 100
	job.ElapsedS = time.Since(job.started).Seconds()
	job.TrackID = folder
	s.mu.Unlock()
}

func (s *Studio) runGroovaJob(job *Job) {
	s.mu.Lock()
	job.Status = "running"
	job.Stage = "Loading GroovaMusic FP8 CUDA..."
	job.started = time.Now()
	job.StartedAt = job.started.Format("15:04:05")
	s.mu.Unlock()

	script := s.resolveGroovaScript()
	if script == "" {
		s.failJob(job, "run_groova_fp8.py not found (pass --groova-script or place ../groova-dit-fp8/ beside spark-music-studio)")
		return
	}
	if s.cfg.GroovaPython == "" || s.cfg.GroovaModels == "" {
		s.failJob(job, "GroovaMusic requires --groova-python and --groova-models")
		return
	}

	folder := makeSlug(job.Title)
	outDir := filepath.Join(s.cfg.MusicDir, folder)
	_ = os.MkdirAll(outDir, 0o755)

	promptObj := map[string]string{
		"style_prompt": job.Style,
		"lyrics":       job.Lyrics,
	}
	pb, _ := json.MarshalIndent(promptObj, "", "  ")
	promptPath := filepath.Join(outDir, "prompt.json")
	if err := os.WriteFile(promptPath, pb, 0o644); err != nil {
		s.failJob(job, err.Error())
		return
	}

	args := []string{
		script,
		"--model-dir", s.cfg.GroovaModels,
		"--input", promptPath,
		"--output-dir", outDir,
		"--streaming",
	}
	if s.cfg.GroovaRepo != "" {
		args = append(args, "--groova-repo", s.cfg.GroovaRepo)
	}
	if job.ABC {
		args = append(args, "--cot")
	}

	cmd := exec.Command(s.cfg.GroovaPython, args...)
	pr, pw, err := os.Pipe()
	if err != nil {
		s.failJob(job, err.Error())
		return
	}
	cmd.Stdout = pw
	cmd.Stderr = pw

	if err := cmd.Start(); err != nil {
		pw.Close()
		pr.Close()
		s.failJob(job, err.Error())
		return
	}
	pw.Close()

	sc := bufio.NewScanner(pr)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		s.mu.Lock()
		job.ElapsedS = time.Since(job.started).Seconds()
		switch {
		case strings.Contains(line, "Loaded base model"):
			job.Stage = "Planning & generating audio (Groova FP8)..."
		case strings.Contains(line, "Decoded chunk"):
			job.Stage = line
		case strings.Contains(line, "TOTAL generation"):
			job.Stage = "Finalizing WAV..."
		}
		job.Logs = append(job.Logs, line)
		if len(job.Logs) > 30 {
			job.Logs = job.Logs[len(job.Logs)-30:]
		}
		s.mu.Unlock()
	}
	pr.Close()

	if err := cmd.Wait(); err != nil {
		s.failJob(job, fmt.Sprintf("groova generation exited: %v", err))
		return
	}

	dstWav := filepath.Join(outDir, "song.wav")
	if _, err := os.Stat(dstWav); err != nil {
		s.failJob(job, "no song.wav produced")
		return
	}

	dur, sz := wavDuration(dstWav)
	meta := TrackMeta{
		ID:          folder,
		Title:       job.Title,
		Artist:      job.Artist,
		Style:       job.Style,
		Lyrics:      job.Lyrics,
		Engine:      "GroovaMusic FP8 CUDA",
		ABC:         job.ABC,
		DurationSec: dur,
		CreatedAt:   time.Now().Format("2006-01-02 15:04"),
		AudioURL:    "/audio/" + folder + "/song.wav",
		SizeMB:      sz,
	}
	if mb, err := json.MarshalIndent(meta, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(outDir, "meta.json"), mb, 0o644)
	}

	if strings.TrimSpace(job.Lyrics) != "" && s.cfg.WhisperXPython != "" {
		syncScript := s.resolveScript("sync_lyrics.py")
		if syncScript != "" {
			if _, err := os.Stat(s.cfg.WhisperXPython); err == nil {
				s.mu.Lock()
				job.Stage = "Syncing lyrics to audio (WhisperX)..."
				s.mu.Unlock()
				args := []string{syncScript}
				if maxOutro := s.loadDefaults().MaxOutroSec; maxOutro > 0 {
					args = append(args, "--max-outro", fmt.Sprintf("%.1f", maxOutro))
				}
				args = append(args, outDir)
				_ = exec.Command(s.cfg.WhisperXPython, args...).Run()
			}
		}
	}

	s.mu.Lock()
	job.Status = "done"
	job.Stage = "Complete"
	job.ElapsedS = time.Since(job.started).Seconds()
	job.TrackID = folder
	s.mu.Unlock()
}

func (s *Studio) failJob(job *Job, msg string) {
	s.mu.Lock()
	job.Status = "error"
	job.Stage = "Failed"
	job.Error = msg
	if !job.started.IsZero() {
		job.ElapsedS = time.Since(job.started).Seconds()
	}
	s.mu.Unlock()
}

func (s *Studio) listTracks() []TrackMeta {
	ents, err := os.ReadDir(s.cfg.MusicDir)
	if err != nil {
		return []TrackMeta{}
	}
	type item struct {
		mtime time.Time
		meta  TrackMeta
	}
	var items []item
	for _, e := range ents {
		if !e.IsDir() || strings.HasPrefix(e.Name(), "_") {
			continue
		}
		id := e.Name()
		dir := filepath.Join(s.cfg.MusicDir, id)
		wavPath := filepath.Join(dir, "song.wav")
		st, err := os.Stat(wavPath)
		if err != nil {
			if m, _ := filepath.Glob(filepath.Join(dir, "*", "music.wav")); len(m) > 0 {
				wavPath = m[len(m)-1]
				st, err = os.Stat(wavPath)
			}
		}
		if err != nil || st == nil {
			continue
		}

		var tm TrackMeta
		if mb, err := os.ReadFile(filepath.Join(dir, "meta.json")); err == nil {
			_ = json.Unmarshal(mb, &tm)
		}
		if tm.ID == "" {
			tm.ID = id
		}
		if tm.Title == "" {
			tm.Title = prettyTitle(id)
		}
		if strings.TrimSpace(tm.Artist) == "" {
			tm.Artist = inferArtist(tm.Title)
		}
		if tm.Engine == "" {
			tm.Engine = "ACE Music v1 Flash"
		}
		if tm.Style == "" {
			if sm, _ := filepath.Glob(filepath.Join(dir, "*", "session.json")); len(sm) > 0 {
				if sb, err := os.ReadFile(sm[len(sm)-1]); err == nil {
					var sess struct {
						Options struct {
							Caption string `json:"caption"`
							Lyrics  string `json:"lyrics"`
							ABC     bool   `json:"abc"`
						} `json:"options"`
					}
					if json.Unmarshal(sb, &sess) == nil {
						tm.Style = sess.Options.Caption
						tm.Lyrics = sess.Options.Lyrics
						tm.ABC = sess.Options.ABC
					}
				}
			}
		}
		dur, sz := wavDuration(wavPath)
		tm.DurationSec = dur
		tm.SizeMB = sz
		if tm.CreatedAt == "" {
			tm.CreatedAt = st.ModTime().Format("2006-01-02 15:04")
		}
		rel, _ := filepath.Rel(s.cfg.MusicDir, wavPath)
		tm.AudioURL = "/audio/" + filepath.ToSlash(rel)
		if _, err := os.Stat(filepath.Join(dir, "video.mp4")); err == nil {
			tm.VideoURL = "/video/" + id + "/video.mp4"
		}
		if _, err := os.Stat(filepath.Join(dir, "score.abc")); err == nil {
			tm.HasScore = true
		}
		if sb, err := os.ReadFile(filepath.Join(dir, "sync.json")); err == nil {
			var sf struct {
				Lines []SyncLine `json:"lines"`
			}
			if json.Unmarshal(sb, &sf) == nil && len(sf.Lines) > 0 {
				tm.Sync = sf.Lines
			}
		}
		items = append(items, item{mtime: st.ModTime(), meta: tm})
	}
	sort.Slice(items, func(i, j int) bool { return items[i].mtime.After(items[j].mtime) })
	out := make([]TrackMeta, len(items))
	for i, it := range items {
		out[i] = it.meta
	}
	return out
}

func extractABCScore(eventsPath, dstPath string) {
	f, err := os.Open(eventsPath)
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	var lastABC string
	for sc.Scan() {
		line := sc.Text()
		if !strings.Contains(line, `"abc"`) {
			continue
		}
		var ev struct {
			Event string `json:"event"`
			Text  string `json:"text"`
		}
		if json.Unmarshal([]byte(line), &ev) == nil && ev.Event == "abc" && ev.Text != "" {
			lastABC = ev.Text
		}
	}
	if strings.TrimSpace(lastABC) != "" {
		_ = os.WriteFile(dstPath, []byte(strings.TrimSpace(lastABC)+"\n"), 0o644)
	}
}

func prettyTitle(id string) string {
	s := id
	for _, pfx := range []string{"studio_", "ace_"} {
		s = strings.TrimPrefix(s, pfx)
	}
	parts := strings.Split(s, "_")
	for i, p := range parts {
		if len(p) > 0 {
			parts[i] = strings.ToUpper(p[:1]) + p[1:]
		}
	}
	return strings.Join(parts, " ")
}

func inferArtist(title string) string {
	for _, sep := range []string{" — ", " – ", " - "} {
		if idx := strings.Index(title, sep); idx > 0 {
			cand := strings.TrimSpace(title[:idx])
			if cand != "" && utf8.RuneCountInString(cand) <= 28 && len(strings.Fields(cand)) <= 3 {
				return cand
			}
		}
	}
	return ""
}

func (s *Studio) defaultsPath() string {
	return filepath.Join(s.cfg.MusicDir, "_defaults.json")
}

func (s *Studio) loadDefaults() RenderDefaults {
	def := RenderDefaults{
		Sampler:     "euler",
		ABC:         true,
		MaxOutroSec: 10,
	}
	b, err := os.ReadFile(s.defaultsPath())
	if err != nil {
		return def
	}
	_ = json.Unmarshal(b, &def)
	if def.Sampler != "euler" && def.Sampler != "ab3" && def.Sampler != "midpoint" {
		def.Sampler = "euler"
	}
	if def.Hissyfilter < 0 || def.Hissyfilter > 1 {
		def.Hissyfilter = 0
	}
	if def.Duration < 0 || def.Duration > 600 {
		def.Duration = 0
	}
	if def.MaxOutroSec < 0 || def.MaxOutroSec > 60 {
		def.MaxOutroSec = 10
	}
	return def
}

func (s *Studio) saveDefaults(d RenderDefaults) error {
	if d.Sampler == "" {
		d.Sampler = "euler"
	}
	if d.Sampler != "euler" && d.Sampler != "ab3" && d.Sampler != "midpoint" {
		return fmt.Errorf("sampler must be euler, ab3, or midpoint")
	}
	if d.Hissyfilter < 0 || d.Hissyfilter > 1 {
		return fmt.Errorf("hissyfilter must be between 0 and 1")
	}
	if d.Duration < 0 || d.Duration > 600 {
		return fmt.Errorf("duration must be between 0 and 600")
	}
	if d.MaxOutroSec < 0 || d.MaxOutroSec > 60 {
		return fmt.Errorf("max_outro_sec must be between 0 (Off) and 60 seconds")
	}
	d.Language = strings.TrimSpace(d.Language)
	d.TimeSignature = strings.TrimSpace(d.TimeSignature)
	d.Artist = strings.TrimSpace(d.Artist)
	b, err := json.MarshalIndent(d, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.defaultsPath() + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, s.defaultsPath())
}

func fileExists(p string) bool {
	if p == "" {
		return false
	}
	if _, err := os.Stat(p); err == nil {
		return true
	}
	_, err := exec.LookPath(p)
	return err == nil
}

func dirExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	b, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_, _ = w.Write(b)
}

func (s *Studio) musicDir() string {
	return s.cfg.MusicDir
}

func (s *Studio) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if s.handleAlbumRoutes(w, r) {
		return
	}
	p := r.URL.Path
	switch {
	case p == "/" && r.Method == http.MethodGet:
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte(indexHTML))
	case p == "/api/health" && r.Method == http.MethodGet:
		acePyOK := fileExists(s.cfg.AcePython)
		aceModelsOK := dirExists(filepath.Join(s.cfg.AceModels, s.cfg.AceLMSubdir)) &&
			dirExists(filepath.Join(s.cfg.AceModels, "dit")) &&
			dirExists(filepath.Join(s.cfg.AceModels, "decoder"))
		aceOK := acePyOK && aceModelsOK
		groovaPyOK := s.cfg.GroovaPython != "" && fileExists(s.cfg.GroovaPython)
		groovaModelsOK := s.cfg.GroovaModels != "" && dirExists(s.cfg.GroovaModels)
		groovaScriptOK := s.resolveGroovaScript() != ""
		groovaOK := groovaPyOK && groovaModelsOK && groovaScriptOK
		defEng := s.cfg.DefaultEngine
		if defEng == "" {
			defEng = "ace"
		}
		wxOK := s.cfg.WhisperXPython != "" && fileExists(s.cfg.WhisperXPython) && s.resolveScript("sync_lyrics.py") != ""
		_, ffErr := exec.LookPath("ffmpeg")
		videoOK := ffErr == nil && fileExists(s.cfg.VideoPython) && s.resolveScript("export_video.py") != ""
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":               aceOK || groovaOK,
			"default_engine":   defEng,
			"engines":          map[string]bool{"ace": aceOK, "groova": groovaOK},
			"music_dir":        s.cfg.MusicDir,
			"track_count":      len(s.listTracks()),
			"ace_python":       s.cfg.AcePython,
			"ace_python_ok":    acePyOK,
			"ace_models":       s.cfg.AceModels,
			"ace_models_ok":    aceModelsOK,
			"lm_backend":       s.cfg.AceLMBackend,
			"lm_subdir":        s.cfg.AceLMSubdir,
			"bits":             s.cfg.AceBits,
			"groova_ok":        groovaOK,
			"groova_models_ok": groovaModelsOK,
			"whisperx_ok":      wxOK,
			"video_ok":         videoOK,
		})
	case p == "/api/defaults" && r.Method == http.MethodGet:
		writeJSON(w, http.StatusOK, s.loadDefaults())
	case p == "/api/defaults" && r.Method == http.MethodPost:
		var d RenderDefaults
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&d); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid json"})
			return
		}
		if err := s.saveDefaults(d); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "defaults": s.loadDefaults()})
	case p == "/api/tracks" && r.Method == http.MethodGet:
		writeJSON(w, http.StatusOK, map[string]any{"tracks": s.listTracks()})
	case p == "/api/tracks" && r.Method == http.MethodPatch:
		id := strings.TrimSpace(r.URL.Query().Get("id"))
		if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, "/\\") {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid track id"})
			return
		}
		baseAbs, err1 := filepath.Abs(s.cfg.MusicDir)
		targetAbs, err2 := filepath.Abs(filepath.Join(s.cfg.MusicDir, id))
		if err1 != nil || err2 != nil || !strings.HasPrefix(targetAbs, baseAbs+string(os.PathSeparator)) {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid track path"})
			return
		}
		st, err := os.Stat(targetAbs)
		if err != nil || !st.IsDir() {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "track not found"})
			return
		}
		var req struct {
			Artist  *string `json:"artist"`
			Title   *string `json:"title"`
			Starred *bool   `json:"starred"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid json"})
			return
		}
		metaPath := filepath.Join(targetAbs, "meta.json")
		var tm TrackMeta
		if mb, err := os.ReadFile(metaPath); err == nil {
			_ = json.Unmarshal(mb, &tm)
		}
		if tm.ID == "" {
			tm.ID = id
		}
		if tm.Title == "" {
			tm.Title = prettyTitle(id)
		}
		if req.Title != nil && strings.TrimSpace(*req.Title) != "" {
			tm.Title = strings.TrimSpace(*req.Title)
		}
		if req.Artist != nil {
			tm.Artist = strings.TrimSpace(*req.Artist)
		}
		if req.Starred != nil {
			tm.Starred = *req.Starred
		}
		mb, err := json.MarshalIndent(tm, "", "  ")
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
			return
		}
		tmp := metaPath + ".tmp"
		if err := os.WriteFile(tmp, mb, 0o644); err != nil || os.Rename(tmp, metaPath) != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "failed to write meta.json"})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "track": tm})
	case p == "/api/tracks" && r.Method == http.MethodDelete:
		id := strings.TrimSpace(r.URL.Query().Get("id"))
		if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, "/\\") {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid track id"})
			return
		}
		s.mu.Lock()
		busy := s.exporting[id]
		s.mu.Unlock()
		if busy {
			writeJSON(w, http.StatusConflict, map[string]any{"error": "track is currently exporting video"})
			return
		}
		baseAbs, err1 := filepath.Abs(s.cfg.MusicDir)
		targetAbs, err2 := filepath.Abs(filepath.Join(s.cfg.MusicDir, id))
		if err1 != nil || err2 != nil || !strings.HasPrefix(targetAbs, baseAbs+string(os.PathSeparator)) {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid track path"})
			return
		}
		st, err := os.Stat(targetAbs)
		if err != nil || !st.IsDir() {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "track not found"})
			return
		}
		if r.URL.Query().Get("force") != "1" {
			if mb, err := os.ReadFile(filepath.Join(targetAbs, "meta.json")); err == nil {
				var tm TrackMeta
				if json.Unmarshal(mb, &tm) == nil && tm.Starred {
					writeJSON(w, http.StatusConflict, map[string]any{"error": "track is starred — unstar it first to delete"})
					return
				}
			}
		}
		if err := os.RemoveAll(targetAbs); err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": fmt.Sprintf("delete failed: %v", err)})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "deleted": id})
	case p == "/api/unload" && r.Method == http.MethodPost:
		s.mu.Lock()
		busy := s.busy
		s.mu.Unlock()
		if busy {
			writeJSON(w, http.StatusConflict, map[string]any{"error": "cannot unload while a song is generating"})
			return
		}
		s.unloadAceWorker()
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "gpu_warm": false})
	case p == "/api/jobs" && r.Method == http.MethodGet:
		s.mu.Lock()
		cp := make([]Job, 0, len(s.jobs))
		for _, j := range s.jobs {
			jj := *j
			if jj.Status == "running" && !jj.started.IsZero() {
				jj.ElapsedS = time.Since(jj.started).Seconds()
			}
			cp = append(cp, jj)
		}
		s.mu.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{
			"jobs":            cp,
			"gpu_warm":        s.isWarm(),
			"idle_unload_min": int(s.cfg.IdleUnload.Minutes()),
		})
	case p == "/api/upload-clip" && r.Method == http.MethodPost:
		if err := r.ParseMultipartForm(64 << 20); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid multipart upload"})
			return
		}
		file, hdr, err := r.FormFile("file")
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "missing 'file' field"})
			return
		}
		defer file.Close()
		clipsDir := filepath.Join(s.cfg.MusicDir, "_clips")
		_ = os.MkdirAll(clipsDir, 0o755)
		var rb [6]byte
		_, _ = rand.Read(rb[:])
		clipID := "clip_" + hex.EncodeToString(rb[:])
		rawPath := filepath.Join(clipsDir, clipID+".upload")
		outWav := filepath.Join(clipsDir, clipID+".wav")
		dst, err := os.Create(rawPath)
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
			return
		}
		_, copyErr := io.Copy(dst, io.LimitReader(file, 64<<20))
		dst.Close()
		defer os.Remove(rawPath)
		if copyErr != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": copyErr.Error()})
			return
		}
		out, err := exec.Command("ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", rawPath, "-ac", "2", "-ar", "48000", outWav).CombinedOutput()
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": fmt.Sprintf("audio decode failed: %v: %s", err, strings.TrimSpace(string(out)))})
			return
		}
		dur, _ := wavDuration(outWav)
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":           true,
			"clip_id":      clipID,
			"name":         hdr.Filename,
			"duration_sec": dur,
		})
	case p == "/api/generate" && r.Method == http.MethodPost:
		var req struct {
			Title             string  `json:"title"`
			Artist            string  `json:"artist"`
			Engine            string  `json:"engine"`
			Style             string  `json:"style"`
			Lyrics            string  `json:"lyrics"`
			ABC               *bool   `json:"abc"`
			ScoreFrom         string  `json:"score_from"`
			StyleFrom         string  `json:"style_from"`
			ClipID            string  `json:"clip_id"`
			ClipMode          string  `json:"clip_mode"`
			ClipAt            float64 `json:"clip_at"`
			Seed              int     `json:"seed"`
			Duration          float64 `json:"duration"`
			BPM               float64 `json:"bpm"`
			KeyScale          string  `json:"keyscale"`
			TimeSignature     string  `json:"timesignature"`
			Language          string  `json:"language"`
			Sampler           string  `json:"sampler"`
			Hissyfilter       float64 `json:"hissyfilter"`
			ScoreSemitones    int     `json:"score_semitones"`
			ScoreOctaves      int     `json:"score_octaves"`
			ScoreBPM          float64 `json:"score_bpm"`
			ScoreSpeed        float64 `json:"score_speed"`
			ScoreChords       *bool   `json:"score_chords"`
			ScoreInstrumental bool    `json:"score_instrumental"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid json"})
			return
		}
		req.Engine = strings.ToLower(strings.TrimSpace(req.Engine))
		if req.Engine == "" {
			req.Engine = s.cfg.DefaultEngine
			if req.Engine == "" {
				req.Engine = "ace"
			}
		}
		if req.Engine != "ace" && req.Engine != "groova" {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "engine must be 'ace' or 'groova'"})
			return
		}
		req.Style = strings.TrimSpace(req.Style)
		if req.Style == "" {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "style prompt is required"})
			return
		}
		if req.Engine == "ace" {
			totalChars := utf8.RuneCountInString(req.Style) + utf8.RuneCountInString(req.Lyrics)
			if totalChars > 4096 {
				writeJSON(w, http.StatusBadRequest, map[string]any{
					"error": fmt.Sprintf("style + lyrics is %d characters (max 4096 for ACE Music v1 Flash — trim by %d characters)", totalChars, totalChars-4096),
				})
				return
			}
		}
		if req.Duration < 0 || req.Duration > 600 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "duration must be between 0 (Auto) and 600 seconds"})
			return
		}
		if req.Seed < 0 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "seed must be >= 0"})
			return
		}
		if req.ClipAt < 0 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "clip_at must be >= 0"})
			return
		}
		if req.BPM < 0 || req.BPM > 300 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "bpm must be between 0 (Auto) and 300"})
			return
		}
		if req.Hissyfilter < 0 || req.Hissyfilter > 1 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "hissyfilter must be between 0 and 1"})
			return
		}
		if req.ScoreSemitones < -12 || req.ScoreSemitones > 12 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "score_semitones must be between -12 and 12"})
			return
		}
		if req.ScoreOctaves < -2 || req.ScoreOctaves > 2 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "score_octaves must be between -2 and 2"})
			return
		}
		if req.ScoreBPM < 0 || req.ScoreBPM > 300 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "score_bpm must be between 0 and 300"})
			return
		}
		if req.ScoreSpeed < 0 || (req.ScoreSpeed > 0 && (req.ScoreSpeed < 0.5 || req.ScoreSpeed > 2.0)) {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "score_speed must be between 0.5 and 2.0"})
			return
		}
		if req.Sampler != "" && req.Sampler != "euler" && req.Sampler != "ab3" && req.Sampler != "midpoint" {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "sampler must be euler, ab3, or midpoint"})
			return
		}
		req.ScoreFrom = strings.TrimSpace(req.ScoreFrom)
		if req.ScoreFrom != "" && (strings.Contains(req.ScoreFrom, "..") || strings.ContainsAny(req.ScoreFrom, "/\\")) {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid score_from"})
			return
		}
		req.StyleFrom = strings.TrimSpace(req.StyleFrom)
		if req.StyleFrom != "" && (strings.Contains(req.StyleFrom, "..") || strings.ContainsAny(req.StyleFrom, "/\\")) {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid style_from"})
			return
		}
		req.ClipID = strings.TrimSpace(req.ClipID)
		if req.ClipID != "" && (strings.Contains(req.ClipID, "..") || strings.ContainsAny(req.ClipID, "/\\")) {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid clip_id"})
			return
		}
		if strings.TrimSpace(req.Title) == "" {
			req.Title = "Untitled Track"
		}
		req.Artist = strings.TrimSpace(req.Artist)
		if req.Artist == "" {
			req.Artist = inferArtist(req.Title)
		}
		defs := s.loadDefaults()
		if strings.TrimSpace(req.Sampler) == "" {
			req.Sampler = defs.Sampler
		}
		abcVal := defs.ABC
		if req.ABC != nil {
			abcVal = *req.ABC
		}
		var rb [4]byte
		_, _ = rand.Read(rb[:])
		job := &Job{
			ID:                hex.EncodeToString(rb[:]),
			Title:             strings.TrimSpace(req.Title),
			Artist:            req.Artist,
			Engine:            req.Engine,
			Style:             req.Style,
			Lyrics:            req.Lyrics,
			ABC:               abcVal,
			ScoreFrom:         req.ScoreFrom,
			StyleFrom:         req.StyleFrom,
			ClipID:            req.ClipID,
			ClipMode:          strings.TrimSpace(req.ClipMode),
			ClipAt:            req.ClipAt,
			Seed:              req.Seed,
			Duration:          req.Duration,
			BPM:               req.BPM,
			KeyScale:          strings.TrimSpace(req.KeyScale),
			TimeSignature:     strings.TrimSpace(req.TimeSignature),
			Language:          strings.TrimSpace(req.Language),
			Sampler:           strings.TrimSpace(req.Sampler),
			Hissyfilter:       req.Hissyfilter,
			ScoreSemitones:    req.ScoreSemitones,
			ScoreOctaves:      req.ScoreOctaves,
			ScoreBPM:          req.ScoreBPM,
			ScoreSpeed:        req.ScoreSpeed,
			ScoreChords:       req.ScoreChords,
			ScoreInstrumental: req.ScoreInstrumental,
			Status:            "queued",
			Stage:             "Queued...",
		}
		s.mu.Lock()
		s.jobs = append([]*Job{job}, s.jobs...)
		if len(s.jobs) > 20 {
			s.jobs = s.jobs[:20]
		}
		s.mu.Unlock()
		s.jobQueue <- job
		writeJSON(w, http.StatusAccepted, map[string]any{"ok": true, "job": job})
	case p == "/api/export-video" && r.Method == http.MethodPost:
		id := strings.TrimSpace(r.URL.Query().Get("id"))
		if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, "/\\") {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid track id"})
			return
		}
		trackDir := filepath.Join(s.cfg.MusicDir, id)
		if _, err := os.Stat(filepath.Join(trackDir, "song.wav")); err != nil {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "track not found"})
			return
		}
		mp4Path := filepath.Join(trackDir, "video.mp4")
		if _, err := os.Stat(mp4Path); err == nil && r.URL.Query().Get("force") != "1" {
			writeJSON(w, http.StatusOK, map[string]any{"ok": true, "video_url": "/video/" + id + "/video.mp4", "cached": true})
			return
		}
		script := s.resolveScript("export_video.py")
		if script == "" {
			writeJSON(w, http.StatusNotImplemented, map[string]any{"error": "export_video.py not found next to binary or in --scripts-dir"})
			return
		}
		s.mu.Lock()
		if s.exporting[id] {
			s.mu.Unlock()
			writeJSON(w, http.StatusAccepted, map[string]any{"ok": true, "status": "exporting"})
			return
		}
		s.exporting[id] = true
		s.mu.Unlock()
		defer func() {
			s.mu.Lock()
			delete(s.exporting, id)
			s.mu.Unlock()
		}()
		out, err := exec.Command(s.cfg.VideoPython, script, trackDir).CombinedOutput()
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": fmt.Sprintf("video export failed: %v: %s", err, strings.TrimSpace(string(out)))})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "video_url": "/video/" + id + "/video.mp4"})
	case strings.HasPrefix(p, "/video/") && r.Method == http.MethodGet:
		rel := strings.TrimPrefix(p, "/video/")
		clean := filepath.Clean(rel)
		if strings.HasPrefix(clean, "..") || strings.Contains(clean, ".."+string(os.PathSeparator)) {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		full := filepath.Join(s.cfg.MusicDir, clean)
		if !strings.HasSuffix(strings.ToLower(full), ".mp4") {
			http.Error(w, "only mp4 allowed", http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Type", "video/mp4")
		http.ServeFile(w, r, full)
	case strings.HasPrefix(p, "/audio/") && r.Method == http.MethodGet:
		rel := strings.TrimPrefix(p, "/audio/")
		clean := filepath.Clean(rel)
		if strings.HasPrefix(clean, "..") || strings.Contains(clean, ".."+string(os.PathSeparator)) {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		full := filepath.Join(s.cfg.MusicDir, clean)
		if !strings.HasSuffix(strings.ToLower(full), ".wav") {
			http.Error(w, "only wav allowed", http.StatusForbidden)
			return
		}
		http.ServeFile(w, r, full)
	default:
		http.NotFound(w, r)
	}
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func envIntOr(key string, fallback int) int {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return fallback
}

func defaultAcePython() string {
	if v := strings.TrimSpace(os.Getenv("ACE_PYTHON")); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	for _, p := range []string{
		filepath.Join(".venv", "bin", "python"),
		filepath.Join(home, "venvs", "acemusic", "bin", "python"),
	} {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return "python3"
}

func main() {
	host := flag.String("host", envOr("MUSIC_STUDIO_HOST", "0.0.0.0"), "listen host")
	port := flag.Int("port", envIntOr("MUSIC_STUDIO_PORT", 8360), "listen port")
	musicDir := flag.String("music-dir", envOr("MUSIC_STUDIO_DIR", "./library"), "music library directory")
	defaultEngine := flag.String("engine", envOr("MUSIC_STUDIO_ENGINE", "ace"), "default generation engine (ace | groova)")
	idleUnload := flag.Duration("idle-unload", 30*time.Minute, "keep ACE Music v1 Flash resident in GPU memory until idle for this duration (0 disables)")
	acePy := flag.String("ace-python", defaultAcePython(), "Python executable with acemusic installed")
	aceModels := flag.String("ace-models", envOr("ACE_MODELS_DIR", "./models/ace-music-flash"), "ACE Music v1 Flash weights directory (containing lm-int4/, dit/, decoder/)")
	aceLMBackend := flag.String("lm-backend", envOr("ACE_LM_BACKEND", "nanovllm"), "ACE LM backend (nanovllm | vllm | pytorch)")
	aceBits := flag.String("bits", envOr("ACE_BITS", "4"), "ACE LM quantization bits (4 | 8 | 0 for unquantized)")
	aceLMSubdir := flag.String("lm-subdir", envOr("ACE_LM_SUBDIR", "lm-int4"), "LM weights subdirectory inside --ace-models")
	groovaPy := flag.String("groova-python", envOr("GROOVA_PYTHON", ""), "optional Python executable with groova + torch for GroovaMusic FP8 backend (6-8 GB VRAM)")
	groovaModels := flag.String("groova-models", envOr("GROOVA_MODELS_DIR", ""), "optional GroovaMusic weights directory")
	groovaRepo := flag.String("groova-repo", envOr("GROOVA_REPO", ""), "optional GroovaMusic source repo path")
	groovaScript := flag.String("groova-script", envOr("GROOVA_SCRIPT", ""), "optional path to run_groova_fp8.py (auto-discovers ../groova-dit-fp8/run_groova_fp8.py)")
	sheetSagePy := flag.String("sheetsage-python", envOr("SHEETSAGE_PYTHON", ""), "optional Python executable with SheetSage2 installed for audio-to-ABC cover remixing")
	sheetSageRunner := flag.String("sheetsage-runner", envOr("SHEETSAGE_RUNNER", ""), "optional path to acemusic/cover/sheetsage2_runner.py")
	whisperxPy := flag.String("whisperx-python", envOr("WHISPERX_PYTHON", ""), "optional Python executable with whisperx for automatic lyric sync")
	videoPy := flag.String("video-python", envOr("VIDEO_PYTHON", "python3"), "Python executable with numpy + Pillow for MP4 video export")
	scriptsDir := flag.String("scripts-dir", envOr("MUSIC_STUDIO_SCRIPTS_DIR", ""), "optional directory containing sync_lyrics.py and export_video.py")
	showVer := flag.Bool("version", false, "print Spark Music Studio version and exit")
	flag.Parse()
	if *showVer {
		fmt.Printf("Spark Music Studio v%s\n", studioVersion)
		return
	}

	absMusic, err := filepath.Abs(*musicDir)
	if err == nil {
		*musicDir = absMusic
	}
	_ = os.MkdirAll(*musicDir, 0o755)

	studio := NewStudio(Config{
		MusicDir:       *musicDir,
		DefaultEngine:  strings.ToLower(strings.TrimSpace(*defaultEngine)),
		IdleUnload:     *idleUnload,
		AcePython:      *acePy,
		AceModels:      *aceModels,
		AceLMBackend:   *aceLMBackend,
		AceBits:        *aceBits,
		AceLMSubdir:    *aceLMSubdir,
		GroovaPython:   *groovaPy,
		GroovaModels:   *groovaModels,
		GroovaRepo:      *groovaRepo,
		GroovaScript:    *groovaScript,
		SheetSagePython: *sheetSagePy,
		SheetSageRunner: *sheetSageRunner,
		WhisperXPython:  *whisperxPy,
		VideoPython:    *videoPy,
		ScriptsDir:     *scriptsDir,
	})
	srv := &http.Server{
		Addr:              fmt.Sprintf("%s:%d", *host, *port),
		Handler:           studio,
		ReadHeaderTimeout: 10 * time.Second,
	}
	fmt.Fprintf(os.Stderr, "[spark-music-studio] v%s listening on http://%s:%d (library=%s, default_engine=%s)\n", studioVersion, *host, *port, *musicDir, studio.cfg.DefaultEngine)
	log.Fatal(srv.ListenAndServe())
}
