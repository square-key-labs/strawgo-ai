package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/processors"
)

type rtCollector struct {
	*processors.BaseProcessor
	mu  sync.Mutex
	got []frames.Frame
}

func newRTCollector(name string) *rtCollector {
	c := &rtCollector{}
	c.BaseProcessor = processors.NewBaseProcessor(name, c)
	return c
}

func (c *rtCollector) HandleFrame(_ context.Context, frame frames.Frame, _ frames.FrameDirection) error {
	c.mu.Lock()
	c.got = append(c.got, frame)
	c.mu.Unlock()
	return nil
}

func (c *rtCollector) frames() []frames.Frame {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]frames.Frame(nil), c.got...)
}

func wireRT(t *testing.T, svc processors.FrameProcessor) (*rtCollector, *rtCollector) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	up, down := newRTCollector("up"), newRTCollector("down")
	up.Link(svc)
	svc.Link(down)
	for _, p := range []processors.FrameProcessor{up, svc, down} {
		if err := p.Start(ctx); err != nil {
			t.Fatal(err)
		}
	}
	t.Cleanup(func() {
		_ = svc.Stop()
		_ = up.Stop()
		_ = down.Stop()
		cancel()
	})
	return up, down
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

func countOf[T frames.Frame](fs []frames.Frame) int {
	n := 0
	for _, f := range fs {
		if _, ok := f.(T); ok {
			n++
		}
	}
	return n
}

type fakeRealtime struct {
	mu     sync.Mutex
	conn   *websocket.Conn
	msgs   []map[string]any
	header http.Header
	query  string
	nextID int
}

func (f *fakeRealtime) serve(t *testing.T) string {
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		f.mu.Lock()
		f.header, f.query, f.conn = r.Header.Clone(), r.URL.RawQuery, conn
		f.mu.Unlock()
		defer conn.Close()
		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var msg map[string]any
			_ = json.Unmarshal(data, &msg)
			f.mu.Lock()
			f.msgs = append(f.msgs, msg)
			f.mu.Unlock()
		}
	}))
	t.Cleanup(server.Close)
	return "ws" + strings.TrimPrefix(server.URL, "http")
}

func (f *fakeRealtime) received() []map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]map[string]any(nil), f.msgs...)
}

func (f *fakeRealtime) ofType(typ string) []map[string]any {
	var out []map[string]any
	for _, m := range f.received() {
		if m["type"] == typ {
			out = append(out, m)
		}
	}
	return out
}

func (f *fakeRealtime) write(t *testing.T, format string, args ...any) {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.conn.WriteMessage(websocket.TextMessage, []byte(fmt.Sprintf(format, args...))); err != nil {
		t.Fatal(err)
	}
}

func (f *fakeRealtime) waitCreates(t *testing.T, n int) []map[string]any {
	t.Helper()
	eventually(t, fmt.Sprintf("%d response.create", n), func() bool { return len(f.ofType("response.create")) >= n })
	return f.ofType("response.create")
}

func (f *fakeRealtime) created(t *testing.T, create map[string]any) string {
	t.Helper()
	f.mu.Lock()
	f.nextID++
	id := fmt.Sprintf("resp_%d", f.nextID)
	f.mu.Unlock()
	meta, _ := json.Marshal(create["response"].(map[string]any)["metadata"])
	f.write(t, `{"type":"response.created","response":{"id":%q,"status":"in_progress","metadata":%s}}`, id, meta)
	return id
}

func (f *fakeRealtime) delta(t *testing.T, responseID string, fill byte, n int) {
	t.Helper()
	f.write(t, `{"type":"response.output_audio.delta","response_id":%q,"delta":%q}`, responseID, base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{fill}, n)))
}

func (f *fakeRealtime) done(t *testing.T, responseID, status string) {
	t.Helper()
	f.write(t, `{"type":"response.done","response":{"id":%q,"status":%q}}`, responseID, status)
}

func newRealtimeRig(t *testing.T, config RealtimeTTSConfig) (*fakeRealtime, *RealtimeTTSService, *rtCollector, *rtCollector) {
	t.Helper()
	fake := &fakeRealtime{}
	config.BaseURL = fake.serve(t)
	config.APIKey = "secret"
	if config.SampleRate == 0 {
		config.SampleRate = TTSNativeSampleRate
	}
	s := NewRealtimeTTSService(config)
	up, down := wireRT(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	eventually(t, "session.update", func() bool { return len(fake.ofType("session.update")) == 1 })
	return fake, s, up, down
}

func audioBytes(fs []frames.Frame) []byte {
	var out []byte
	for _, f := range fs {
		if a, ok := f.(*frames.TTSAudioFrame); ok {
			out = append(out, a.Data...)
		}
	}
	return out
}

func TestRealtimeTTSWireFormat(t *testing.T) {
	fake, s, _, _ := newRealtimeRig(t, RealtimeTTSConfig{Instructions: "Warm."})
	fake.mu.Lock()
	header, query := fake.header, fake.query
	fake.mu.Unlock()
	if header.Get("Authorization") != "Bearer secret" || query != "model="+DefaultRealtimeTTSModel {
		t.Fatalf("header=%v query=%q", header, query)
	}
	update := fake.received()[0]
	session := update["session"].(map[string]any)
	output := session["audio"].(map[string]any)["output"].(map[string]any)
	format := output["format"].(map[string]any)
	if session["type"] != "realtime" || session["instructions"] != RealtimeTTSInstructions || output["speed"] != 1.0 ||
		format["type"] != "audio/pcm" || format["rate"] != float64(TTSNativeSampleRate) {
		t.Fatalf("session.update = %v", update)
	}
	if input := session["audio"].(map[string]any)["input"].(map[string]any); input["turn_detection"] != nil {
		t.Fatalf("turn detection = %v", input)
	}
	_ = s.QueueFrame(frames.NewTTSSpeakFrame("Read this."), frames.Downstream)
	create := fake.waitCreates(t, 1)[0]
	response := create["response"].(map[string]any)
	meta := response["metadata"].(map[string]any)
	if response["conversation"] != "none" || create["event_id"] != meta["sentence_id"] || meta["context_id"] == "" {
		t.Fatalf("response.create = %v", create)
	}
	if !strings.HasSuffix(response["instructions"].(string), "Delivery instructions: Warm.") {
		t.Fatalf("instructions = %q", response["instructions"])
	}
	if v := response["audio"].(map[string]any)["output"].(map[string]any)["voice"]; v != DefaultRealtimeTTSVoice {
		t.Fatalf("voice = %v", v)
	}
	if r := response["reasoning"].(map[string]any); r["effort"] != DefaultRealtimeTTSReasoningEffort {
		t.Fatalf("reasoning = %v", r)
	}
	content := response["input"].([]any)[0].(map[string]any)["content"].([]any)[0].(map[string]any)
	if content["type"] != "input_text" || content["text"] != "Read this." {
		t.Fatalf("content = %v", content)
	}
}

func TestRealtimeTTSReasoningOnlyForReasoningModels(t *testing.T) {
	for model, want := range map[string]bool{
		"gpt-realtime-2.1-mini": true, "gpt-realtime-2": true, "gpt-realtime-2-mini": true,
		"gpt-realtime-2025-08-28": false, "gpt-realtime": false, "gpt-realtime-mini": false,
	} {
		if got := isReasoningModel(model); got != want {
			t.Fatalf("%s: %v", model, got)
		}
	}
}

func TestRealtimeTTSPlaysSentencesInOrder(t *testing.T) {
	fake, s, _, down := newRealtimeRig(t, RealtimeTTSConfig{})
	_ = s.QueueFrame(frames.NewLLMFullResponseStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMTextFrame("First one. Second one. "), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMFullResponseEndFrame(), frames.Downstream)
	creates := fake.waitCreates(t, 2)
	first, second := fake.created(t, creates[0]), fake.created(t, creates[1])
	fake.delta(t, second, 2, 480)
	fake.done(t, second, "completed")
	fake.delta(t, first, 1, 480)
	fake.delta(t, first, 1, 480)
	fake.done(t, first, "completed")
	eventually(t, "turn end", func() bool { return countOf[*frames.LLMFullResponseEndFrame](down.frames()) == 1 })
	fs := down.frames()
	want := append(bytes.Repeat([]byte{1}, 960), bytes.Repeat([]byte{2}, 480)...)
	if !bytes.Equal(audioBytes(fs), want) {
		t.Fatalf("audio out of order: %v", audioBytes(fs))
	}
	if countOf[*frames.TTSStartedFrame](fs) != 1 || countOf[*frames.TTSStoppedFrame](fs) != 1 {
		t.Fatalf("expected one started and one stopped")
	}
}

func TestRealtimeTTSInterruptionCancelsResponses(t *testing.T) {
	fake, s, up, down := newRealtimeRig(t, RealtimeTTSConfig{})
	_ = s.QueueFrame(frames.NewLLMFullResponseStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMTextFrame("One. Two. Three. "), frames.Downstream)
	creates := fake.waitCreates(t, 3)
	first, second := fake.created(t, creates[0]), fake.created(t, creates[1])
	fake.delta(t, first, 1, 480)
	eventually(t, "audio", func() bool { return countOf[*frames.TTSAudioFrame](down.frames()) == 1 })
	_ = s.QueueFrame(frames.NewInterruptionFrame(), frames.Downstream)
	eventually(t, "cancels", func() bool { return len(fake.ofType("response.cancel")) == 2 })
	cancelled := map[any]bool{}
	for _, m := range fake.ofType("response.cancel") {
		cancelled[m["response_id"]] = true
	}
	if !cancelled[first] || !cancelled[second] {
		t.Fatalf("cancelled %v", cancelled)
	}
	fake.write(t, `{"type":"error","error":{"type":"invalid_request_error","code":"response_cancel_not_active","message":"no active response"}}`)
	fake.delta(t, second, 9, 480)
	late := fake.created(t, creates[2])
	eventually(t, "late response cancelled", func() bool {
		for _, m := range fake.ofType("response.cancel") {
			if m["response_id"] == late {
				return true
			}
		}
		return false
	})
	fake.delta(t, late, 9, 480)
	_ = s.QueueFrame(frames.NewTTSSpeakFrame("After."), frames.Downstream)
	after := fake.created(t, fake.waitCreates(t, 4)[3])
	fake.delta(t, after, 3, 480)
	fake.done(t, after, "cancelled")
	eventually(t, "next speech", func() bool { return bytes.Contains(audioBytes(down.frames()), []byte{3}) })
	if bytes.Contains(audioBytes(down.frames()), []byte{9}) {
		t.Fatal("audio from a cancelled response was played")
	}
	if n := countOf[*frames.ErrorFrame](up.frames()); n != 0 {
		t.Fatalf("errors reported: %d", n)
	}
}

func TestRealtimeTTSRejectedRequestEndsContext(t *testing.T) {
	fake, s, up, down := newRealtimeRig(t, RealtimeTTSConfig{})
	_ = s.QueueFrame(frames.NewLLMFullResponseStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMTextFrame("Good. Bad. "), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMFullResponseEndFrame(), frames.Downstream)
	creates := fake.waitCreates(t, 2)
	good := fake.created(t, creates[0])
	fake.write(t, `{"type":"error","error":{"type":"invalid_request_error","code":"invalid_value","message":"bad","event_id":%q}}`, creates[1]["event_id"])
	fake.delta(t, good, 1, 480)
	began := time.Now()
	fake.done(t, good, "completed")
	eventually(t, "turn end", func() bool { return countOf[*frames.LLMFullResponseEndFrame](down.frames()) == 1 })
	if d := time.Since(began); d > time.Second {
		t.Fatalf("context ended by the stop timeout after %v", d)
	}
	if countOf[*frames.ErrorFrame](up.frames()) != 1 {
		t.Fatalf("expected one error")
	}
}

func TestRealtimeTTSResamplesToPipelineRate(t *testing.T) {
	fake, s, _, down := newRealtimeRig(t, RealtimeTTSConfig{SampleRate: 16000})
	_ = s.QueueFrame(frames.NewTTSSpeakFrame("Hi."), frames.Downstream)
	id := fake.created(t, fake.waitCreates(t, 1)[0])
	fake.delta(t, id, 0, 4800)
	fake.done(t, id, "completed")
	eventually(t, "stopped", func() bool { return countOf[*frames.TTSStoppedFrame](down.frames()) == 1 })
	if n := len(audioBytes(down.frames())); n < 3000 || n > 3400 {
		t.Fatalf("resampled bytes = %d", n)
	}
	for _, f := range down.frames() {
		if a, ok := f.(*frames.TTSAudioFrame); ok && a.SampleRate != 16000 {
			t.Fatalf("rate = %d", a.SampleRate)
		}
	}
}

func TestRealtimeTTSSpeedUpdateSendsSessionUpdate(t *testing.T) {
	fake, s, _, _ := newRealtimeRig(t, RealtimeTTSConfig{})
	speed := 1.25
	_ = s.QueueFrame(frames.NewTTSUpdateSettingsFrame(frames.TTSSettings{Speed: &speed}), frames.Downstream)
	eventually(t, "second session.update", func() bool { return len(fake.ofType("session.update")) == 2 })
	output := fake.ofType("session.update")[1]["session"].(map[string]any)["audio"].(map[string]any)["output"].(map[string]any)
	if output["speed"] != 1.25 {
		t.Fatalf("speed = %v", output["speed"])
	}
}

func TestRealtimeTTSErrorWithoutEventIDEndsOldestPendingSentence(t *testing.T) {
	fake, s, up, down := newRealtimeRig(t, RealtimeTTSConfig{})
	_ = s.QueueFrame(frames.NewLLMFullResponseStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMTextFrame("Bad. Good. "), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMFullResponseEndFrame(), frames.Downstream)
	creates := fake.waitCreates(t, 2)
	fake.write(t, `{"type":"error","error":{"type":"invalid_request_error","code":"invalid_value","message":"bad"}}`)
	good := fake.created(t, creates[1])
	fake.delta(t, good, 2, 480)
	began := time.Now()
	fake.done(t, good, "completed")
	eventually(t, "turn end", func() bool { return countOf[*frames.LLMFullResponseEndFrame](down.frames()) == 1 })
	if d := time.Since(began); d > time.Second {
		t.Fatalf("context ended by the stop timeout after %v", d)
	}
	if !bytes.Equal(audioBytes(down.frames()), bytes.Repeat([]byte{2}, 480)) {
		t.Fatalf("audio = %v", audioBytes(down.frames()))
	}
	if countOf[*frames.ErrorFrame](up.frames()) != 1 {
		t.Fatalf("expected one error")
	}
}

func TestRealtimeTTSRejectedSessionUpdateLeavesSentencesAlone(t *testing.T) {
	fake, s, up, down := newRealtimeRig(t, RealtimeTTSConfig{})
	_ = s.QueueFrame(frames.NewTTSSpeakFrame("Hello."), frames.Downstream)
	create := fake.waitCreates(t, 1)[0]
	speed := 9.0
	_ = s.QueueFrame(frames.NewTTSUpdateSettingsFrame(frames.TTSSettings{Speed: &speed}), frames.Downstream)
	eventually(t, "second session.update", func() bool { return len(fake.ofType("session.update")) == 2 })
	update := fake.ofType("session.update")[1]
	if update["event_id"] == nil || update["event_id"] == "" {
		t.Fatalf("session.update has no event_id: %v", update)
	}
	fake.write(t, `{"type":"error","error":{"type":"invalid_request_error","code":"invalid_value","message":"speed","event_id":%q}}`, update["event_id"])
	eventually(t, "error", func() bool { return countOf[*frames.ErrorFrame](up.frames()) == 1 })
	id := fake.created(t, create)
	fake.delta(t, id, 5, 480)
	fake.done(t, id, "completed")
	eventually(t, "stopped", func() bool { return countOf[*frames.TTSStoppedFrame](down.frames()) == 1 })
	if !bytes.Equal(audioBytes(down.frames()), bytes.Repeat([]byte{5}, 480)) {
		t.Fatalf("the rejected session.update ended the sentence: audio = %d bytes", len(audioBytes(down.frames())))
	}
	if n := len(fake.ofType("response.cancel")); n != 0 {
		t.Fatalf("cancels = %d", n)
	}
}
