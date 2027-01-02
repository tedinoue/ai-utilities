package main

import (
	"archive/zip"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type Album struct {
	ID          string   `json:"id"`
	Title       string   `json:"title"`
	Artist      string   `json:"artist,omitempty"`
	Year        string   `json:"year,omitempty"`
	Description string   `json:"description,omitempty"`
	CoverURL    string   `json:"cover_url,omitempty"`
	TrackIDs    []string `json:"track_ids"`
	CreatedAt   string   `json:"created_at"`
	UpdatedAt   string   `json:"updated_at"`
}

func (s *Studio) albumsPath() string {
	return filepath.Join(s.musicDir(), "_albums.json")
}

func (s *Studio) albumCoversDir() string {
	return filepath.Join(s.musicDir(), "_album_covers")
}

func (s *Studio) loadAlbums() []Album {
	b, err := os.ReadFile(s.albumsPath())
	if err != nil {
		return []Album{}
	}
	var list []Album
	if err := json.Unmarshal(b, &list); err != nil || list == nil {
		return []Album{}
	}
	for i := range list {
		if list[i].TrackIDs == nil {
			list[i].TrackIDs = []string{}
		}
	}
	return list
}

func (s *Studio) saveAlbums(list []Album) error {
	if list == nil {
		list = []Album{}
	}
	b, err := json.MarshalIndent(list, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.albumsPath() + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, s.albumsPath())
}

func cleanTrackIDs(ids []string) []string {
	out := make([]string, 0, len(ids))
	seen := map[string]bool{}
	for _, raw := range ids {
		id := strings.TrimSpace(raw)
		if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, "/\\") || seen[id] {
			continue
		}
		seen[id] = true
		out = append(out, id)
	}
	return out
}

func safeFilename(name string) string {
	s := strings.TrimSpace(name)
	if s == "" {
		return "Untitled"
	}
	var b strings.Builder
	for _, r := range s {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == ' ' || r == '-' || r == '_' || r == '.' || r == '(' || r == ')' || r == '\'':
			b.WriteRune(r)
		default:
			b.WriteRune(' ')
		}
	}
	out := strings.Join(strings.Fields(b.String()), " ")
	if out == "" {
		return "Untitled"
	}
	if len(out) > 80 {
		out = strings.TrimSpace(out[:80])
	}
	return out
}

// handleAlbumRoutes handles /api/albums*, /album-covers/*. Returns true if matched.
func (s *Studio) handleAlbumRoutes(w http.ResponseWriter, r *http.Request) bool {
	p := r.URL.Path
	switch {
	case p == "/api/albums" && r.Method == http.MethodGet:
		s.mu.Lock()
		albums := s.loadAlbums()
		s.mu.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{"albums": albums})
		return true

	case p == "/api/albums" && r.Method == http.MethodPost:
		var req struct {
			Title       string   `json:"title"`
			Artist      string   `json:"artist"`
			Year        string   `json:"year"`
			Description string   `json:"description"`
			TrackIDs    []string `json:"track_ids"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<18)).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid json"})
			return true
		}
		title := strings.TrimSpace(req.Title)
		if title == "" {
			title = "Untitled Album"
		}
		var rb [4]byte
		_, _ = rand.Read(rb[:])
		now := time.Now().Format("2006-01-02 15:04")
		year := strings.TrimSpace(req.Year)
		if year == "" {
			year = time.Now().Format("2006")
		}
		alb := Album{
			ID:          "alb_" + time.Now().Format("20060102_150405") + "_" + hex.EncodeToString(rb[:]),
			Title:       title,
			Artist:      strings.TrimSpace(req.Artist),
			Year:        year,
			Description: strings.TrimSpace(req.Description),
			TrackIDs:    cleanTrackIDs(req.TrackIDs),
			CreatedAt:   now,
			UpdatedAt:   now,
		}
		s.mu.Lock()
		list := append([]Album{alb}, s.loadAlbums()...)
		err := s.saveAlbums(list)
		s.mu.Unlock()
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
			return true
		}
		writeJSON(w, http.StatusCreated, map[string]any{"ok": true, "album": alb})
		return true

	case p == "/api/albums" && r.Method == http.MethodPatch:
		id := strings.TrimSpace(r.URL.Query().Get("id"))
		if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, "/\\") {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid album id"})
			return true
		}
		var req struct {
			Title       *string   `json:"title"`
			Artist      *string   `json:"artist"`
			Year        *string   `json:"year"`
			Description *string   `json:"description"`
			TrackIDs    *[]string `json:"track_ids"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<18)).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid json"})
			return true
		}
		s.mu.Lock()
		list := s.loadAlbums()
		idx := -1
		for i := range list {
			if list[i].ID == id {
				idx = i
				break
			}
		}
		if idx < 0 {
			s.mu.Unlock()
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "album not found"})
			return true
		}
		if req.Title != nil && strings.TrimSpace(*req.Title) != "" {
			list[idx].Title = strings.TrimSpace(*req.Title)
		}
		if req.Artist != nil {
			list[idx].Artist = strings.TrimSpace(*req.Artist)
		}
		if req.Year != nil {
			list[idx].Year = strings.TrimSpace(*req.Year)
		}
		if req.Description != nil {
			list[idx].Description = strings.TrimSpace(*req.Description)
		}
		if req.TrackIDs != nil {
			list[idx].TrackIDs = cleanTrackIDs(*req.TrackIDs)
		}
		list[idx].UpdatedAt = time.Now().Format("2006-01-02 15:04")
		updated := list[idx]
		err := s.saveAlbums(list)
		s.mu.Unlock()
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
			return true
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "album": updated})
		return true

	case p == "/api/albums" && r.Method == http.MethodDelete:
		id := strings.TrimSpace(r.URL.Query().Get("id"))
		if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, "/\\") {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid album id"})
			return true
		}
		s.mu.Lock()
		list := s.loadAlbums()
		kept := make([]Album, 0, len(list))
		found := false
		for _, a := range list {
			if a.ID == id {
				found = true
				continue
			}
			kept = append(kept, a)
		}
		if !found {
			s.mu.Unlock()
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "album not found"})
			return true
		}
		err := s.saveAlbums(kept)
		s.mu.Unlock()
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
			return true
		}
		for _, ext := range []string{".png", ".jpg", ".jpeg", ".webp"} {
			_ = os.Remove(filepath.Join(s.albumCoversDir(), id+ext))
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "deleted": id})
		return true

	case p == "/api/albums/cover" && r.Method == http.MethodPost:
		id := strings.TrimSpace(r.URL.Query().Get("id"))
		if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, "/\\") {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid album id"})
			return true
		}
		if err := r.ParseMultipartForm(12 << 20); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "upload too large or invalid form (max 10 MB)"})
			return true
		}
		file, hdr, err := r.FormFile("file")
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "missing image file"})
			return true
		}
		defer file.Close()
		ext := strings.ToLower(filepath.Ext(hdr.Filename))
		if ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp" {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "only PNG, JPG, or WebP cover images are allowed"})
			return true
		}
		data, err := io.ReadAll(io.LimitReader(file, 10<<20))
		if err != nil || len(data) == 0 {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "empty or unreadable image"})
			return true
		}
		_ = os.MkdirAll(s.albumCoversDir(), 0o755)
		for _, oldExt := range []string{".png", ".jpg", ".jpeg", ".webp"} {
			_ = os.Remove(filepath.Join(s.albumCoversDir(), id+oldExt))
		}
		fname := id + ext
		dstPath := filepath.Join(s.albumCoversDir(), fname)
		if err := os.WriteFile(dstPath, data, 0o644); err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "failed to save cover art"})
			return true
		}
		coverURL := fmt.Sprintf("/album-covers/%s?v=%d", fname, time.Now().Unix())
		s.mu.Lock()
		list := s.loadAlbums()
		var updated *Album
		for i := range list {
			if list[i].ID == id {
				list[i].CoverURL = coverURL
				list[i].UpdatedAt = time.Now().Format("2006-01-02 15:04")
				cp := list[i]
				updated = &cp
				break
			}
		}
		if updated != nil {
			_ = s.saveAlbums(list)
		}
		s.mu.Unlock()
		if updated == nil {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "album not found"})
			return true
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "album": updated})
		return true

	case strings.HasPrefix(p, "/album-covers/") && r.Method == http.MethodGet:
		name := filepath.Base(strings.TrimPrefix(p, "/album-covers/"))
		if name == "" || strings.Contains(name, "..") {
			http.Error(w, "forbidden", http.StatusForbidden)
			return true
		}
		ext := strings.ToLower(filepath.Ext(name))
		if ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp" {
			http.Error(w, "forbidden", http.StatusForbidden)
			return true
		}
		http.ServeFile(w, r, filepath.Join(s.albumCoversDir(), name))
		return true

	case p == "/api/albums/export" && r.Method == http.MethodGet:
		id := strings.TrimSpace(r.URL.Query().Get("id"))
		if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, "/\\") {
			writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid album id"})
			return true
		}
		s.mu.Lock()
		list := s.loadAlbums()
		s.mu.Unlock()
		var alb *Album
		for i := range list {
			if list[i].ID == id {
				cp := list[i]
				alb = &cp
				break
			}
		}
		if alb == nil {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "album not found"})
			return true
		}

		// Map track metadata
		allTracks := s.listTracks()
		tmap := make(map[string]TrackMeta, len(allTracks))
		for _, t := range allTracks {
			tmap[t.ID] = t
		}

		zipName := safeFilename(alb.Title) + ".zip"
		w.Header().Set("Content-Type", "application/zip")
		w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s"`, zipName))

		zw := zip.NewWriter(w)
		defer zw.Close()

		var m3u strings.Builder
		m3u.WriteString("#EXTM3U\n")
		var notes strings.Builder
		notes.WriteString(alb.Title + "\n")
		if alb.Artist != "" {
			notes.WriteString("Artist: " + alb.Artist + "\n")
		}
		if alb.Year != "" {
			notes.WriteString("Year: " + alb.Year + "\n")
		}
		if alb.Description != "" {
			notes.WriteString("\n" + alb.Description + "\n")
		}
		notes.WriteString("\nTracklist:\n")

		trackNum := 0
		for _, tid := range alb.TrackIDs {
			tm, ok := tmap[tid]
			if !ok {
				continue
			}
			wavPath := filepath.Join(s.musicDir(), tid, "song.wav")
			st, err := os.Stat(wavPath)
			if err != nil {
				continue
			}
			trackNum++
			entryName := fmt.Sprintf("%02d - %s.wav", trackNum, safeFilename(tm.Title))
			fh := &zip.FileHeader{
				Name:     entryName,
				Method:   zip.Store, // uncompressed WAV streams fast with zero CPU burn
				Modified: st.ModTime(),
			}
			if dst, err := zw.CreateHeader(fh); err == nil {
				if src, err := os.Open(wavPath); err == nil {
					_, _ = io.Copy(dst, src)
					src.Close()
				}
			}
			durInt := int(tm.DurationSec + 0.5)
			dispArtist := tm.Artist
			if dispArtist == "" {
				dispArtist = alb.Artist
			}
			if dispArtist != "" {
				m3u.WriteString(fmt.Sprintf("#EXTINF:%d,%s - %s\n%s\n", durInt, dispArtist, tm.Title, entryName))
			} else {
				m3u.WriteString(fmt.Sprintf("#EXTINF:%d,%s\n%s\n", durInt, tm.Title, entryName))
			}
			notes.WriteString(fmt.Sprintf("  %02d. %s (%d:%02d)%s\n",
				trackNum, tm.Title, durInt/60, durInt%60,
				func() string {
					if tm.Artist != "" {
						return " — " + tm.Artist
					}
					return ""
				}()))
		}

		// Include cover artwork if uploaded
		for _, ext := range []string{".png", ".jpg", ".jpeg", ".webp"} {
			cp := filepath.Join(s.albumCoversDir(), alb.ID+ext)
			if b, err := os.ReadFile(cp); err == nil {
				if dst, err := zw.Create("cover" + ext); err == nil {
					_, _ = dst.Write(b)
				}
				break
			}
		}

		if dst, err := zw.Create("playlist.m3u"); err == nil {
			_, _ = io.WriteString(dst, m3u.String())
		}
		if dst, err := zw.Create("tracklist.txt"); err == nil {
			_, _ = io.WriteString(dst, notes.String())
		}
		if dst, err := zw.Create("album.json"); err == nil {
			if jb, err := json.MarshalIndent(alb, "", "  "); err == nil {
				_, _ = dst.Write(jb)
			}
		}
		return true
	}
	return false
}
