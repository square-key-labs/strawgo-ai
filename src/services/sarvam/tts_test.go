package sarvam

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

type ttsCollector struct {
	*processors.BaseProcessor
	mu  sync.Mutex
	got []frames.Frame
}

func newTTSCollector(name string) *ttsCollector {
	c := &ttsCollector{}
	c.BaseProcessor = processors.NewBaseProcessor(name, c)
	return c
}

func (c *ttsCollector) HandleFrame(_ context.Context, frame frames.Frame, _ frames.FrameDirection) error {
	c.mu.Lock()
	c.got = append(c.got, frame)
	c.mu.Unlock()
	return nil
}

func (c *ttsCollector) count(match func(frames.Frame) bool) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	n := 0
	for _, f := range c.got {
		if match(f) {
			n++
		}
	}
	return n
}

func isError(f frames.Frame) bool {
	_, ok := f.(*frames.ErrorFrame)
	return ok
}

func isStopped(f frames.Frame) bool {
	_, ok := f.(*frames.TTSStoppedFrame)
	return ok
}

func waitUntil(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func TestTTSFieldsVoiceControlsOnV3AndV4Flash(t *testing.T) {
	for _, model := range []string{"bulbul:v3", "bulbul:v4-flash"} {
		settings := ttsSettings(TTSConfig{Model: model, DictID: "dict-1", Params: map[string]any{"pitch": 0.2, "loudness": 1.5, "temperature": 0.3}})
		for _, ws := range []bool{true, false} {
			m := ttsFields(settings, 24000, ws)
			if m["pitch"] != 0.2 || m["loudness"] != 1.5 || m["temperature"] != 0.3 || m["dict_id"] != "dict-1" {
				t.Fatalf("%s ws=%v fields = %v", model, ws, m)
			}
		}
	}
	m := ttsFields(ttsSettings(TTSConfig{Model: "bulbul:v2", Params: map[string]any{"temperature": 0.3}}), 24000, false)
	if _, ok := m["temperature"]; ok {
		t.Fatalf("bulbul:v2 sent temperature: %v", m)
	}
}

func TestTTSErrorReportedOnceAndEndsTurnAtOnce(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer c.Close()
		for {
			_, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			var msg struct {
				Type string `json:"type"`
			}
			_ = json.Unmarshal(data, &msg)
			if msg.Type == "text" {
				_ = c.WriteMessage(websocket.TextMessage, []byte(`{"type":"error","data":{"message":"Text too long","request_id":"req-9"}}`))
			}
		}
	}))
	t.Cleanup(srv.Close)
	s := NewTTSService(TTSConfig{APIKey: "k", URL: "ws" + srv.URL[len("http"):], SampleRate: 16000})
	ctx, cancel := context.WithCancel(context.Background())
	up, down := newTTSCollector("up"), newTTSCollector("down")
	up.Link(s)
	s.Link(down)
	for _, p := range []processors.FrameProcessor{up, s, down} {
		if err := p.Start(ctx); err != nil {
			t.Fatal(err)
		}
	}
	t.Cleanup(func() {
		_ = s.Stop()
		_ = up.Stop()
		_ = down.Stop()
		cancel()
	})
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	began := time.Now()
	_ = s.QueueFrame(frames.NewTTSSpeakFrame("Namaste."), frames.Downstream)
	waitUntil(t, "turn ended", func() bool { return down.count(isStopped) == 1 })
	if d := time.Since(began); d >= tts.DefaultStopTimeout {
		t.Fatalf("turn ended by the stop timeout after %v", d)
	}
	time.Sleep(50 * time.Millisecond)
	if n := up.count(isError); n != 1 {
		t.Fatalf("errors = %d", n)
	}
}

func TestTTSDefaultModelFollowsVoice(t *testing.T) {
	cases := []struct {
		config       TTSConfig
		model, voice string
	}{
		{TTSConfig{}, "bulbul:v4-flash", "shubh_en_narration_gentle"},
		{TTSConfig{VoiceID: "priya"}, "bulbul:v3", "priya"},
		{TTSConfig{VoiceID: "rupali"}, "bulbul:v3", "rupali"},
		{TTSConfig{Model: "bulbul:v4-flash", VoiceID: "priya"}, "bulbul:v4-flash", "priya"},
		{TTSConfig{Model: "bulbul:v3"}, "bulbul:v3", "shubh"},
	}
	for _, c := range cases {
		got := ttsSettings(c.config)
		if got.Model != c.model || got.Voice != c.voice {
			t.Fatalf("%+v: got %s/%s, want %s/%s", c.config, got.Model, got.Voice, c.model, c.voice)
		}
	}
}
