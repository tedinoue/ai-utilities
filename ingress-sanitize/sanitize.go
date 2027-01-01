package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

// Counts tracks how many invisible or hidden items were stripped per category.
type Counts struct {
	UnicodeTags        int `json:"unicode_tags"`
	VariationSelectors int `json:"variation_selectors"`
	ZeroWidth          int `json:"zero_width"`
	BidiControls       int `json:"bidi_controls"`
	HiddenHTML         int `json:"hidden_html"`
}

// Total returns the total count of stripped characters/blocks.
func (c Counts) Total() int {
	return c.UnicodeTags + c.VariationSelectors + c.ZeroWidth + c.BidiControls + c.HiddenHTML
}

// Result is the structured output of Sanitize.
type Result struct {
	Text          string `json:"text"`
	Flagged       bool   `json:"flagged"`
	TotalStripped int    `json:"total_stripped"`
	Counts        Counts `json:"counts"`
	Warning       string `json:"warning,omitempty"`
	Source        string `json:"source,omitempty"`
}

var (
	reHTMLComment = regexp.MustCompile(`(?s)<!--.*?-->`)
	reHiddenBlock = regexp.MustCompile(`(?is)<(script|style|noscript|template)\b[^>]*>.*?</(?:script|style|noscript|template)>`)
	reHiddenElem  = regexp.MustCompile(`(?is)<([a-z][a-z0-9]*)\b[^>]*\bstyle\s*=\s*["'][^"']*(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:[^0-9.]|$)|font-size\s*:\s*0(?:px|pt|em|rem|%)?(?:[^0-9.]|$))[^"']*["'][^>]*>.*?</[a-z][a-z0-9]*>`)
)

func isUnicodeTag(r rune) bool {
	return r >= 0xE0000 && r <= 0xE007F
}

func isVarSelectorSupp(r rune) bool {
	return r >= 0xE0100 && r <= 0xE01EF
}

func isBidiControl(r rune) bool {
	return (r >= 0x202A && r <= 0x202E) || (r >= 0x2066 && r <= 0x2069)
}

func isZeroWidthOrInvisible(r rune, idx int) bool {
	switch r {
	case 0x200B, // ZERO WIDTH SPACE
		0x200E, // LEFT-TO-RIGHT MARK
		0x200F, // RIGHT-TO-LEFT MARK
		0x2060, // WORD JOINER
		0x2061, // FUNCTION APPLICATION
		0x2062, // INVISIBLE TIMES
		0x2063, // INVISIBLE SEPARATOR
		0x2064, // INVISIBLE PLUS
		0x00AD, // SOFT HYPHEN
		0x034F, // COMBINING GRAPHEME JOINER
		0x061C, // ARABIC LETTER MARK
		0x180E: // MONGOLIAN VOWEL SEPARATOR
		return true
	case 0xFEFF: // BOM — strip non-leading BOMs
		return idx > 0
	}
	if r >= 0x206A && r <= 0x206F {
		return true
	}
	return false
}

// Sanitize strips invisible Unicode smuggling (tags, sneaky variation selectors,
// zero-width/format controls, bidi overrides) and optionally hidden HTML/CSS blocks.
// If stripped counts cross tampering thresholds, Flagged=true and a warning banner
// is prepended to Text when prependBanner is true.
func Sanitize(input string, isHTML bool, source string, prependBanner bool) Result {
	var counts Counts
	work := input

	if isHTML {
		work = reHTMLComment.ReplaceAllStringFunc(work, func(_ string) string {
			counts.HiddenHTML++
			return ""
		})
		work = reHiddenBlock.ReplaceAllStringFunc(work, func(_ string) string {
			counts.HiddenHTML++
			return ""
		})
		work = reHiddenElem.ReplaceAllStringFunc(work, func(_ string) string {
			counts.HiddenHTML++
			return ""
		})
	}

	var b strings.Builder
	b.Grow(len(work))
	idx := 0
	for _, r := range work {
		switch {
		case isUnicodeTag(r):
			counts.UnicodeTags++
		case isVarSelectorSupp(r):
			counts.VariationSelectors++
		case isBidiControl(r):
			counts.BidiControls++
		case isZeroWidthOrInvisible(r, idx):
			counts.ZeroWidth++
		default:
			b.WriteRune(r)
		}
		idx++
	}

	cleaned := b.String()
	total := counts.Total()
	flagged := counts.UnicodeTags >= 8 ||
		counts.VariationSelectors >= 8 ||
		counts.BidiControls >= 4 ||
		counts.ZeroWidth >= 20

	var warning string
	if flagged {
		var parts []string
		if counts.UnicodeTags > 0 {
			parts = append(parts, fmt.Sprintf("%d unicode_tags", counts.UnicodeTags))
		}
		if counts.VariationSelectors > 0 {
			parts = append(parts, fmt.Sprintf("%d variation_selectors", counts.VariationSelectors))
		}
		if counts.BidiControls > 0 {
			parts = append(parts, fmt.Sprintf("%d bidi_controls", counts.BidiControls))
		}
		if counts.ZeroWidth > 0 {
			parts = append(parts, fmt.Sprintf("%d zero_width", counts.ZeroWidth))
		}
		if counts.HiddenHTML > 0 {
			parts = append(parts, fmt.Sprintf("%d hidden_html", counts.HiddenHTML))
		}
		srcLabel := source
		if srcLabel == "" {
			srcLabel = "untrusted input"
		}
		warning = fmt.Sprintf(
			"[SANITIZER WARNING: stripped %d invisible/hidden items (%s) from %s — possible prompt injection]",
			total, strings.Join(parts, ", "), srcLabel,
		)
		if prependBanner {
			cleaned = warning + "\n\n" + cleaned
		}
	}

	return Result{
		Text:          cleaned,
		Flagged:       flagged,
		TotalStripped: total,
		Counts:        counts,
		Warning:       warning,
		Source:        source,
	}
}

var logMu sync.Mutex

func logFlagged(res Result) {
	if !res.Flagged {
		return
	}
	logPath := os.Getenv("INGRESS_SANITIZE_LOG")
	if logPath == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return
		}
		logPath = filepath.Join(home, ".cache", "ingress_sanitizer.jsonl")
	}
	rec := map[string]any{
		"ts":             time.Now().UTC().Format(time.RFC3339),
		"source":         res.Source,
		"total_stripped": res.TotalStripped,
		"counts":         res.Counts,
	}
	line, err := json.Marshal(rec)
	if err != nil {
		return
	}
	logMu.Lock()
	defer logMu.Unlock()
	_ = os.MkdirAll(filepath.Dir(logPath), 0o755)
	f, err := os.OpenFile(logPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(line, '\n'))
}
