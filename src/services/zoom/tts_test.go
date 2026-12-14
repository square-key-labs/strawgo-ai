package zoom

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

type fakeZoom struct {
	mu     sync.Mutex
	bodies []map[string]any
	header http.Header
	status int
}

func (f *fakeZoom) serve(t *testing.T) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		f.mu.Lock()
		f.bodies = append(f.bodies, body)
		f.header = r.Header.Clone()
		status := f.status
		f.mu.Unlock()
		if status != 0 {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(`{"reason":"Unauthorized","message":"Invalid token"}`))
			return
		}
		_, _ = w.Write(make([]byte, 2*NativeSampleRate/10))
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func TestZoomTTSRequestAndResampling(t *testing.T) {
	fake := &fakeZoom{}
	s := NewHTTPTTSService(TTSConfig{APIKey: "secret", URL: fake.serve(t), Voice: "ava", Speed: 1.2, Volume: 2})
	body, err := s.Synthesize(context.Background(), tts.Request{Text: "Hello.", Settings: s.Settings(), SampleRate: 16000})
	if err != nil {
		t.Fatal(err)
	}
	audio, err := io.ReadAll(body)
	body.Close()
	if err != nil {
		t.Fatal(err)
	}
	if n := len(audio); n < 3100 || n > 3400 {
		t.Fatalf("100 ms at 16 kHz = %d bytes", n)
	}
	fake.mu.Lock()
	defer fake.mu.Unlock()
	got := fake.bodies[0]
	if got["input"] != "Hello." || got["response_format"] != "pcm_44100" || got["voice"] != "ava" || got["speed"] != 1.2 || got["volume"] != 2.0 {
		t.Fatalf("body = %v", got)
	}
	if fake.header.Get("Authorization") != "Bearer secret" || !strings.HasPrefix(fake.header.Get("x-zm-trackingid"), "zoom_ai_community_strawgo_") {
		t.Fatalf("header = %v", fake.header)
	}
}

func TestZoomTTSSplitsLongText(t *testing.T) {
	fake := &fakeZoom{}
	s := NewHTTPTTSService(TTSConfig{APIKey: "k", URL: fake.serve(t)})
	text := strings.Repeat("word ", 1000)
	body, err := s.Synthesize(context.Background(), tts.Request{Text: text, Settings: s.Settings(), SampleRate: NativeSampleRate})
	if err != nil {
		t.Fatal(err)
	}
	audio, _ := io.ReadAll(body)
	body.Close()
	if len(audio) != 2*2*NativeSampleRate/10 {
		t.Fatalf("audio = %d bytes", len(audio))
	}
	fake.mu.Lock()
	defer fake.mu.Unlock()
	if len(fake.bodies) != 2 {
		t.Fatalf("requests = %d", len(fake.bodies))
	}
	first, second := fake.bodies[0]["input"].(string), fake.bodies[1]["input"].(string)
	if len([]rune(first)) > maxInputChars || first+" "+second != text {
		t.Fatalf("split %d + %d", len(first), len(second))
	}
}

func TestZoomTTSErrorNamesReasonAndCategory(t *testing.T) {
	fake := &fakeZoom{status: http.StatusUnauthorized}
	s := NewHTTPTTSService(TTSConfig{APIKey: "k", URL: fake.serve(t)})
	_, err := s.Synthesize(context.Background(), tts.Request{Text: "Hi.", Settings: s.Settings(), SampleRate: 16000})
	if err == nil || !strings.Contains(err.Error(), "HTTP 401 Unauthorized Invalid token") || !strings.Contains(err.Error(), "x-zm-trackingid") {
		t.Fatalf("err = %v", err)
	}
	var status interface{ HTTPStatusCode() int }
	if !errors.As(err, &status) || frames.ClassifyError(err) != frames.ErrorCategoryAuthentication {
		t.Fatalf("category = %v", frames.ClassifyError(err))
	}
}

func TestZoomTTSCloseEndsTheResponse(t *testing.T) {
	for name, text := range map[string]string{"one piece": "short text", "two pieces": strings.Repeat("word ", 1000)} {
		t.Run(name, func(t *testing.T) {
			ended := make(chan struct{})
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				defer close(ended)
				_, _ = w.Write(make([]byte, 320))
				w.(http.Flusher).Flush()
				<-r.Context().Done()
			}))
			defer srv.Close()
			s := NewHTTPTTSService(TTSConfig{APIKey: "k", URL: srv.URL, HTTPClient: srv.Client()})
			body, err := s.Synthesize(context.Background(), tts.Request{Text: text, Settings: s.Settings(), SampleRate: NativeSampleRate})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := body.Read(make([]byte, 320)); err != nil {
				t.Fatal(err)
			}
			_ = body.Close()
			select {
			case <-ended:
			case <-time.After(2 * time.Second):
				t.Fatal("closing the reader left the HTTP response open")
			}
		})
	}
}
