package soniox

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/reconnect"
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
	dropAfter   int
	lastRequest int
	pong        bool
	failResume  bool
	pingsAfter  int
	first       chan *websocket.Conn
}

func (f *fakeSoniox) serve(t *testing.T) string {
	t.Helper()
	f.first = make(chan *websocket.Conn, 1)
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/resume" && f.failResume {
			http.Error(w, "unavailable", http.StatusServiceUnavailable)
			return
		}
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
		refuse, dropAfter, lastRequest := f.refuse, f.dropAfter, f.lastRequest
		firstStream := len(f.configs) == 1 && !resume
		f.mu.Unlock()
		switch {
		case resume && refuse:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"error_type":"reconnect_failed","error_message":"stream gone"}`))
		case resume:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"reconnected","reconnect_token":"t2","last_request":`+strconv.Itoa(lastRequest)+`}`))
		default:
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"reconnect","reconnect_url":"`+f.url+`/resume","reconnect_token":"t1"}`))
		}
		if firstStream && dropAfter == 0 {
			f.first <- conn
		}
		count := 0
		for {
			mt, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if mt != websocket.BinaryMessage {
				var ping struct {
					Type string `json:"type"`
					ID   int    `json:"id"`
				}
				if json.Unmarshal(data, &ping) == nil && ping.Type == "ping" {
					f.mu.Lock()
					if count >= 2 {
						f.pingsAfter++
					}
					pong := f.pong
					f.mu.Unlock()
					if pong {
						_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"pong","id":`+strconv.Itoa(ping.ID)+`}`))
					}
				}
				continue
			}
			f.mu.Lock()
			f.audio = append(f.audio, data)
			if resume {
				f.reconnected = append(f.reconnected, data[0])
			}
			f.mu.Unlock()
			count++
			if firstStream && dropAfter > 0 && count == dropAfter {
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

func startSoniox(t *testing.T, cfg STTConfig, tune func(*STTService)) (*STTService, *recorder) {
	t.Helper()
	cfg.APIKey = "k"
	cfg.SampleRate = 16000
	s := NewSTTService(cfg)
	if tune != nil {
		tune(s)
	}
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
	fake := &fakeSoniox{dropAfter: 2, lastRequest: 2}
	url := fake.serve(t)
	s, rec := startSoniox(t, STTConfig{URL: url, EnableReconnect: true}, nil)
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
	fake := &fakeSoniox{refuse: true, dropAfter: 2}
	url := fake.serve(t)
	s, rec := startSoniox(t, STTConfig{URL: url, EnableReconnect: true}, func(s *STTService) { s.resume.retryDelay = 10 * time.Millisecond })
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

func shortReconnect(s *STTService) {
	s.resume.pingEvery = 30 * time.Millisecond
	s.resume.timeout = 150 * time.Millisecond
	s.resume.window = 300 * time.Millisecond
	s.resume.tickEvery = 5 * time.Millisecond
}

func TestSonioxPongAcknowledgesWhatWasSentBeforeThePing(t *testing.T) {
	fake := &fakeSoniox{pong: true, lastRequest: 0}
	url := fake.serve(t)
	s, _ := startSoniox(t, STTConfig{URL: url, EnableReconnect: true}, shortReconnect)
	conn := <-fake.first
	s.SendAudio(marked(1))
	s.SendAudio(marked(2))
	eventually(t, "a ping after the audio", func() bool {
		fake.mu.Lock()
		defer fake.mu.Unlock()
		return fake.pingsAfter >= 2
	})
	fake.mu.Lock()
	fake.pong = false
	fake.mu.Unlock()
	time.Sleep(20 * time.Millisecond)
	s.SendAudio(marked(3))
	eventually(t, "audio 3", func() bool {
		fake.mu.Lock()
		defer fake.mu.Unlock()
		return len(fake.audio) == 3
	})
	_ = conn.UnderlyingConn().Close()
	eventually(t, "resent audio", func() bool { _, _, got := fake.snapshot(); return len(got) >= 1 })
	time.Sleep(50 * time.Millisecond)
	if _, _, got := fake.snapshot(); string(got) != "\x03" {
		t.Fatalf("resent = %v, want only the audio after the acknowledged ping", got)
	}
}

func TestSonioxOverduePongReconnectsToTheStream(t *testing.T) {
	fake := &fakeSoniox{lastRequest: 0}
	url := fake.serve(t)
	s, rec := startSoniox(t, STTConfig{URL: url, EnableReconnect: true}, shortReconnect)
	<-fake.first
	s.SendAudio(marked(1))
	eventually(t, "a resume after the pong was overdue", func() bool { _, resumes, _ := fake.snapshot(); return len(resumes) == 1 })
	eventually(t, "unacknowledged audio resent", func() bool { _, _, got := fake.snapshot(); return string(got) == "\x01" })
	configs, _, _ := fake.snapshot()
	if len(configs) != 1 {
		t.Fatalf("configs = %d, want the stream resumed, not restarted", len(configs))
	}
	rec.mu.Lock()
	defer rec.mu.Unlock()
	if len(rec.errs) != 0 {
		t.Fatalf("errors = %v", rec.errs)
	}
}

func TestSonioxReconnectWindowExpiryStartsAFreshStream(t *testing.T) {
	fake := &fakeSoniox{dropAfter: 2, failResume: true}
	url := fake.serve(t)
	s, _ := startSoniox(t, STTConfig{URL: url, EnableReconnect: true}, shortReconnect)
	s.SendAudio(marked(1))
	s.SendAudio(marked(2))
	<-fake.first
	began := time.Now()
	eventually(t, "drop noticed", func() bool {
		s.resume.mu.Lock()
		defer s.resume.mu.Unlock()
		return s.resume.offline
	})
	s.SendAudio(marked(3))
	eventually(t, "fresh stream", func() bool { configs, _, _ := fake.snapshot(); return len(configs) == 2 })
	if d := time.Since(began); d < 300*time.Millisecond {
		t.Fatalf("fresh stream after %v, before the reconnect window closed", d)
	}
	if _, resumes, _ := fake.snapshot(); len(resumes) != 0 {
		t.Fatalf("resumed = %d", len(resumes))
	}
	eventually(t, "audio held during the outage sent on the fresh stream", func() bool {
		fake.mu.Lock()
		defer fake.mu.Unlock()
		return fake.audio[len(fake.audio)-1][0] == 3
	})
}

func TestSonioxResumeResendsAllAudioHeldDuringOutage(t *testing.T) {
	fake := &fakeSoniox{dropAfter: 2, lastRequest: 2}
	url := fake.serve(t)
	s, rec := startSoniox(t, STTConfig{URL: url, EnableReconnect: true}, nil)
	s.SendAudio(marked(1))
	s.SendAudio(marked(2))
	conn := <-fake.first
	eventually(t, "interim", func() bool {
		rec.mu.Lock()
		defer rec.mu.Unlock()
		return len(rec.transcripts) == 1
	})
	_ = conn.UnderlyingConn().Close()
	const n = 700
	for i := 0; i < n; i++ {
		s.SendAudio(make([]byte, 640))
	}
	deadline := time.Now().Add(4 * time.Second)
	got := 0
	for time.Now().Before(deadline) {
		_, _, r := fake.snapshot()
		got = len(r)
		if got == n {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if dropped := s.session.Load().Dropped(); got != n || dropped != 0 {
		t.Fatalf("resumed stream received %d of %d audio frames sent during a 14 s outage (700 x 20 ms); session dropped %d", got, n, dropped)
	}
}

func TestSonioxRefusedResumeRetryDoesNotDropTheFreshStream(t *testing.T) {
	var opens, freshClosed atomic.Int32
	first := make(chan *websocket.Conn, 1)
	var base string
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		if r.URL.Path == "/resume" {
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"error_type":"reconnect_failed","error_message":"expired"}`))
			return
		}
		n := opens.Add(1)
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"reconnect","reconnect_url":"`+base+`/resume","reconnect_token":"t1"}`))
		if n == 1 {
			first <- conn
		}
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				if n == 2 {
					freshClosed.Add(1)
				}
				return
			}
		}
	}))
	t.Cleanup(server.Close)
	base = "ws" + strings.TrimPrefix(server.URL, "http")

	s, _ := startSoniox(t, STTConfig{URL: base, EnableReconnect: true}, func(s *STTService) { s.resume.retryDelay = 450 * time.Millisecond })
	conn := <-first
	eventually(t, "reconnect token", func() bool {
		s.resume.mu.Lock()
		defer s.resume.mu.Unlock()
		return s.resume.token == "t1"
	})
	_ = conn.Close()
	eventually(t, "fresh stream", func() bool { return opens.Load() == 2 })
	time.Sleep(600 * time.Millisecond)
	if freshClosed.Load() != 0 || opens.Load() != 2 {
		t.Fatalf("fresh stream dropped by the refused resume's retry: opens=%d freshClosed=%d", opens.Load(), freshClosed.Load())
	}
}

func TestSonioxKeepaliveIsSentAfterQueuedAudio(t *testing.T) {
	got := make(chan []byte, 4)
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			got <- data
		}
	}))
	t.Cleanup(server.Close)

	r := newStreamReconnect()
	r.offline = false
	r.token = "t1"
	sess := reconnect.New(reconnect.Config{
		Endpoint: func() (string, http.Header) { return "ws" + strings.TrimPrefix(server.URL, "http"), nil },
	})
	r.send(sess, reconnect.Message{Type: websocket.BinaryMessage, Data: []byte("audio")})
	r.keepalive(sess, reconnect.Message{Type: websocket.TextMessage, Data: keepaliveMessage})
	sess.Start(context.Background())
	t.Cleanup(func() { sess.Close(false) })

	for i, want := range []string{"audio", string(keepaliveMessage)} {
		select {
		case data := <-got:
			if string(data) != want {
				t.Fatalf("message %d on the wire = %q, want %q", i+1, data, want)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("timed out waiting for message %d", i+1)
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.unacked) != 2 || string(r.unacked[0].msg.Data) != "audio" || r.unacked[1].n != 2 {
		t.Fatalf("tracked = %+v, want audio as request 1 and the keepalive as request 2", r.unacked)
	}
}

func TestSonioxKeepaliveSkippedWhileOffline(t *testing.T) {
	r := newStreamReconnect()
	sess := reconnect.New(reconnect.Config{})
	r.keepalive(sess, reconnect.Message{Type: websocket.TextMessage, Data: keepaliveMessage})
	if len(r.unacked) != 0 || r.sent != 0 {
		t.Fatalf("keepalive tracked while offline: %+v", r.unacked)
	}
}
