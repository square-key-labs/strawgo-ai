package soniox

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/stt"
)

type recorder struct {
	mu          sync.Mutex
	transcripts []stt.Transcript
	errs        []error
}

func (r *recorder) Transcript(t stt.Transcript) {
	r.mu.Lock()
	r.transcripts = append(r.transcripts, t)
	r.mu.Unlock()
}

func (r *recorder) Push(frames.Frame, frames.FrameDirection) {}

func (r *recorder) Error(err error, _ bool) {
	r.mu.Lock()
	r.errs = append(r.errs, err)
	r.mu.Unlock()
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

type fakeSoniox struct {
	mu          sync.Mutex
	url         string
	configs     []map[string]any
	resumes     []map[string]any
	audio       [][]byte
	reconnected []byte
	refuse      bool
	first       chan *websocket.Conn
}

func (f *fakeSoniox) serve(t *testing.T) string {
	t.Helper()
	f.first = make(chan *websocket.Conn, 1)
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		_, data, err := conn.ReadMessage()
		if err != nil {
			return
		}
		var first map[string]any
		_ = json.Unmarshal(data, &first)
		resume := r.URL.Path == "/resume"
		f.mu.Lock()
		if resume {
			f.resumes = append(f.resumes, first)
		} else {
			f.configs = append(f.configs, first)
		}
		refuse := f.refuse
		firstStream := len(f.configs) == 1 && !resume
		f.mu.Unlock()
		switch {
		case resume && refuse:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"error_type":"reconnect_failed","error_message":"stream gone"}`))
		case resume:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"reconnected","reconnect_token":"t2","last_request":2}`))
		default:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"reconnect","reconnect_url":"`+f.url+`/resume","reconnect_token":"t1"}`))
		}
		count := 0
		for {
			mt, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if mt != websocket.BinaryMessage {
				continue
			}
			f.mu.Lock()
			f.audio = append(f.audio, data)
			if resume {
				f.reconnected = append(f.reconnected, data[0])
			}
			f.mu.Unlock()
			count++
			if firstStream && count == 2 {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"seq":1,"tokens":[{"text":"hel","is_final":false}]}`))
				f.first <- conn
				return
			}
		}
	}))
	t.Cleanup(server.Close)
	f.url = "ws" + strings.TrimPrefix(server.URL, "http")
	return f.url
}

func (f *fakeSoniox) snapshot() (configs, resumes []map[string]any, reconnected []byte) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]map[string]any(nil), f.configs...), append([]map[string]any(nil), f.resumes...), append([]byte(nil), f.reconnected...)
}

func startSoniox(t *testing.T, cfg STTConfig) (*STTService, *recorder) {
	t.Helper()
	cfg.APIKey = "k"
	cfg.SampleRate = 16000
	s := NewSTTService(cfg)
	rec := &recorder{}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	if err := s.Connect(ctx, rec); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Disconnect(false) })
	return s, rec
}

func marked(b byte) []byte {
	return []byte{b, 0, b, 0}
}

func TestSonioxReconnectResumesTheStreamAndResendsWhatWasMissing(t *testing.T) {
	fake := &fakeSoniox{}
	url := fake.serve(t)
	s, rec := startSoniox(t, STTConfig{URL: url, EnableReconnect: true})
	s.SendAudio(marked(1))
	s.SendAudio(marked(2))
	conn := <-fake.first
	eventually(t, "interim", func() bool {
		rec.mu.Lock()
		defer rec.mu.Unlock()
		return len(rec.transcripts) == 1
	})
	_ = conn.UnderlyingConn().Close()
	s.SendAudio(marked(3))
	s.SendAudio(marked(4))
	eventually(t, "resent audio", func() bool { _, _, got := fake.snapshot(); return len(got) >= 2 })
	s.SendAudio(marked(5))
	eventually(t, "audio after resume", func() bool { _, _, got := fake.snapshot(); return len(got) == 3 })

	configs, resumes, got := fake.snapshot()
	if len(configs) != 1 || configs[0]["enable_reconnect"] != true {
		t.Fatalf("configs = %v", configs)
	}
	if len(resumes) != 1 || resumes[0]["type"] != "reconnect" || resumes[0]["reconnect_token"] != "t1" || resumes[0]["last_seq"] != float64(1) {
		t.Fatalf("reconnect request = %v", resumes)
	}
	if string(got) != "\x03\x04\x05" {
		t.Fatalf("audio on the resumed connection = %v, want 3 4 5", got)
	}
	rec.mu.Lock()
	defer rec.mu.Unlock()
	for _, tr := range rec.transcripts {
		if tr.Final {
			t.Fatalf("the turn was cut short by a resumed drop: %+v", rec.transcripts)
		}
	}
}

func TestSonioxRefusedReconnectStartsAFreshStream(t *testing.T) {
	fake := &fakeSoniox{refuse: true}
	url := fake.serve(t)
	s, rec := startSoniox(t, STTConfig{URL: url, EnableReconnect: true})
	s.resume.retryDelay = 10 * time.Millisecond
	s.SendAudio(marked(1))
	s.SendAudio(marked(2))
	conn := <-fake.first
	eventually(t, "interim", func() bool {
		rec.mu.Lock()
		defer rec.mu.Unlock()
		return len(rec.transcripts) == 1
	})
	_ = conn.UnderlyingConn().Close()
	eventually(t, "fresh stream", func() bool { configs, _, _ := fake.snapshot(); return len(configs) == 2 })
	_, resumes, _ := fake.snapshot()
	if len(resumes) != 1 {
		t.Fatalf("reconnect attempts = %d, want one", len(resumes))
	}
	s.SendAudio(marked(9))
	eventually(t, "audio on the fresh stream", func() bool {
		fake.mu.Lock()
		defer fake.mu.Unlock()
		return fake.audio[len(fake.audio)-1][0] == 9
	})
}

func TestSonioxReconnectIsOffByDefault(t *testing.T) {
	cfg := NewSTTService(STTConfig{}).config()
	if _, ok := cfg["enable_reconnect"]; ok {
		t.Fatalf("enable_reconnect sent by default: %v", cfg)
	}
	if NewSTTService(STTConfig{}).resume != nil {
		t.Fatal("reconnect tracking on by default")
	}
}

func TestSonioxEmptyFinalizeConfirmationIsReported(t *testing.T) {
	s := NewSTTService(STTConfig{})
	rec := &recorder{}
	s.sink = rec
	s.onMessage([]byte(`{"tokens":[{"text":"<fin>","is_final":true}]}`))
	rec.mu.Lock()
	defer rec.mu.Unlock()
	if len(rec.transcripts) != 1 || rec.transcripts[0].Text != "" || !rec.transcripts[0].Finalized {
		t.Fatalf("transcripts = %+v", rec.transcripts)
	}
}
