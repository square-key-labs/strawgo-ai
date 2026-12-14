package plivo

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

type collector struct {
	*processors.BaseProcessor
	mu  sync.Mutex
	got []frames.Frame
}

func newCollector(name string) *collector {
	c := &collector{}
	c.BaseProcessor = processors.NewBaseProcessor(name, c)
	return c
}

func (c *collector) HandleFrame(_ context.Context, frame frames.Frame, _ frames.FrameDirection) error {
	c.mu.Lock()
	c.got = append(c.got, frame)
	c.mu.Unlock()
	return nil
}

func (c *collector) frames() []frames.Frame {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]frames.Frame(nil), c.got...)
}

func wire(t *testing.T, svc processors.FrameProcessor) (*collector, *collector) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	up, down := newCollector("up"), newCollector("down")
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

func waitFor(t *testing.T, what string, cond func() bool) {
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

func count[T frames.Frame](fs []frames.Frame) int {
	n := 0
	for _, f := range fs {
		if _, ok := f.(T); ok {
			n++
		}
	}
	return n
}

type fakePlivo struct {
	mu     sync.Mutex
	msgs   []map[string]any
	header http.Header
	path   string
	hold   bool
	conn   *websocket.Conn
}

func audioMessage(contextID string, audio []byte) []byte {
	msg := binary.LittleEndian.AppendUint16(nil, uint16(len(contextID)))
	msg = append(msg, contextID...)
	return append(msg, audio...)
}

func (f *fakePlivo) write(kind int, data []byte) {
	f.mu.Lock()
	defer f.mu.Unlock()
	_ = f.conn.WriteMessage(kind, data)
}

func (f *fakePlivo) serve(t *testing.T) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		f.mu.Lock()
		f.header, f.path, f.conn = r.Header.Clone(), r.URL.Path, conn
		f.mu.Unlock()
		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var msg map[string]any
			_ = json.Unmarshal(data, &msg)
			f.mu.Lock()
			f.msgs = append(f.msgs, msg)
			hold := f.hold
			f.mu.Unlock()
			id, _ := msg["context_id"].(string)
			if hold || msg["type"] != "text" {
				continue
			}
			if text, _ := msg["text"].(string); strings.TrimSpace(text) != "" {
				f.write(websocket.BinaryMessage, audioMessage(id, make([]byte, 320)))
				f.write(websocket.TextMessage, []byte(fmt.Sprintf(`{"type":"timestamps","context_id":%q,"chars":["H","i"," ","y","o","u"],"start_ms":[0,50,100,150,200,250],"duration_ms":[50,50,50,50,50,50]}`, id)))
			}
			if msg["finish"] == true {
				f.write(websocket.TextMessage, []byte(fmt.Sprintf(`{"type":"done","context_id":%q}`, id)))
			}
		}
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http")
}

func (f *fakePlivo) received() []map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]map[string]any(nil), f.msgs...)
}

func TestPlivoTTSTokenTurn(t *testing.T) {
	fake := &fakePlivo{}
	s := NewTTSService(TTSConfig{AuthID: "MA1", AuthToken: "tok", ClientRef: "bot", URL: fake.serve(t), Language: "hi-IN", SampleRate: 16000})
	_, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMFullResponseStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMTextFrame("Hi"), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMTextFrame(" you"), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMFullResponseEndFrame(), frames.Downstream)
	waitFor(t, "turn end", func() bool { return count[*frames.LLMFullResponseEndFrame](down.frames()) == 1 })

	fake.mu.Lock()
	header, path := fake.header, fake.path
	fake.mu.Unlock()
	if path != "/v1/Account/MA1/TTS/Realtime" || header.Get("Authorization") != "Basic TUExOnRvaw==" || header.Get("client-ref") != "bot" {
		t.Fatalf("path=%q header=%v", path, header)
	}
	msgs := fake.received()
	if len(msgs) != 3 {
		t.Fatalf("messages = %v", msgs)
	}
	first, second, finish := msgs[0], msgs[1], msgs[2]
	format := first["output_format"].(map[string]any)
	if first["text"] != "Hi" || first["model_id"] != DefaultModel || first["voice_id"] != DefaultVoice || first["language"] != "hi" ||
		first["timestamps"] != true || format["sample_rate"] != 16000.0 || format["encoding"] != "pcm_s16le" || first["finish"] != false {
		t.Fatalf("first text = %v", first)
	}
	if second["text"] != " you" || second["model_id"] != nil {
		t.Fatalf("second text = %v", second)
	}
	if finish["type"] != "text" || finish["finish"] != true || finish["context_id"] != first["context_id"] || finish["text"] != nil {
		t.Fatalf("finish = %v", finish)
	}
	fs := down.frames()
	var words []string
	for _, f := range fs {
		if tf, ok := f.(*frames.TTSTextFrame); ok {
			words = append(words, tf.Text)
		}
	}
	if strings.Join(words, "|") != "Hi|you|Hi|you" || count[*frames.TTSAudioFrame](fs) != 2 || count[*frames.TTSStoppedFrame](fs) != 1 {
		t.Fatalf("words=%v audio=%d stopped=%d", words, count[*frames.TTSAudioFrame](fs), count[*frames.TTSStoppedFrame](fs))
	}
}

func TestPlivoTTSWordTimes(t *testing.T) {
	words := wordTimes(event{Chars: []string{"H", "i", " ", "y", "o", "u"}, StartMs: []float64{0, 50, 100, 150, 200, 250}, DurationMs: []float64{50, 50, 50, 50, 50, 60}})
	want := []tts.Word{{Text: "Hi", Start: 0, End: 100 * time.Millisecond}, {Text: "you", Start: 150 * time.Millisecond, End: 310 * time.Millisecond}}
	if fmt.Sprint(words) != fmt.Sprint(want) {
		t.Fatalf("words = %v", words)
	}
}

func TestPlivoTTSSentenceModeFlushesEachSentence(t *testing.T) {
	fake := &fakePlivo{}
	s := NewTTSService(TTSConfig{AuthID: "MA1", AuthToken: "tok", URL: fake.serve(t), SampleRate: 16000, AggregateSentences: true})
	_, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMFullResponseStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMTextFrame("One. Two."), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMFullResponseEndFrame(), frames.Downstream)
	waitFor(t, "turn end", func() bool { return count[*frames.LLMFullResponseEndFrame](down.frames()) == 1 })
	var got []string
	for _, m := range fake.received() {
		text, _ := m["text"].(string)
		got = append(got, fmt.Sprintf("%v:%s:%v", m["type"], text, m["finish"]))
	}
	if want := "text:One. :false|flush::<nil>|text:Two. :false|flush::<nil>|text::true"; strings.Join(got, "|") != want {
		t.Fatalf("messages\n got %s\nwant %s", strings.Join(got, "|"), want)
	}
}

func TestPlivoTTSInterruptionCancelsAndSkipsLateError(t *testing.T) {
	fake := &fakePlivo{hold: true}
	s := NewTTSService(TTSConfig{AuthID: "MA1", AuthToken: "tok", URL: fake.serve(t), SampleRate: 16000})
	up, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMFullResponseStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewLLMTextFrame("Hello there"), frames.Downstream)
	waitFor(t, "text sent", func() bool { return len(fake.received()) == 1 })
	id := fake.received()[0]["context_id"].(string)
	fake.write(websocket.BinaryMessage, audioMessage(id, make([]byte, 320)))
	waitFor(t, "audio", func() bool { return count[*frames.TTSAudioFrame](down.frames()) == 1 })
	_ = s.QueueFrame(frames.NewInterruptionFrame(), frames.Downstream)
	waitFor(t, "cancel", func() bool {
		msgs := fake.received()
		return len(msgs) == 2 && msgs[1]["type"] == "cancel" && msgs[1]["context_id"] == id
	})
	fake.write(websocket.TextMessage, []byte(fmt.Sprintf(`{"type":"error","context_id":%q,"code":4001,"message":"cancelled","api_id":"a1"}`, id)))
	fake.write(websocket.TextMessage, []byte(`{"type":"error","code":4029,"message":"no credit","api_id":"a2"}`))
	waitFor(t, "connection error", func() bool { return count[*frames.ErrorFrame](up.frames()) >= 1 })
	time.Sleep(50 * time.Millisecond)
	errs := 0
	for _, f := range up.frames() {
		if e, ok := f.(*frames.ErrorFrame); ok {
			errs++
			if !strings.Contains(e.Error.Error(), "plivo error 4029: no credit (API ID a2)") {
				t.Fatalf("error = %v", e.Error)
			}
		}
	}
	if errs != 1 {
		t.Fatalf("errors = %d", errs)
	}
}

func TestPlivoHTTPTTSRequest(t *testing.T) {
	var path, auth string
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path, auth = r.URL.Path, r.Header.Get("Authorization")
		_ = json.NewDecoder(r.Body).Decode(&body)
		_, _ = w.Write(make([]byte, 640))
	}))
	t.Cleanup(srv.Close)
	seed := int64(7)
	s := NewHTTPTTSService(TTSConfig{AuthID: "MA1", AuthToken: "tok", URL: srv.URL, Language: "en_in", Speed: 1.1, Volume: 1.5, Seed: &seed})
	r, err := s.Synthesize(context.Background(), tts.Request{Text: "Hello.", Settings: s.Settings(), SampleRate: 8000})
	if err != nil {
		t.Fatal(err)
	}
	audio, _ := io.ReadAll(r)
	r.Close()
	if len(audio) != 640 || path != "/v1/Account/MA1/TTS" || auth != "Basic TUExOnRvaw==" {
		t.Fatalf("audio=%d path=%q auth=%q", len(audio), path, auth)
	}
	if body["text"] != "Hello." || body["language"] != "en-IN" || body["pace"] != 1.1 || body["volume"] != 1.5 || body["seed"] != 7.0 || body["timestamps"] != nil {
		t.Fatalf("body = %v", body)
	}
}

func TestPlivoLanguage(t *testing.T) {
	for in, want := range map[string]string{"en-US": "en-US", "en_gb": "en-GB", "hi-IN": "hi", "ta": "ta", "EN-AU": "en-AU", "en-NZ": "en"} {
		if got := Language(in); got != want {
			t.Fatalf("%s -> %s, want %s", in, got, want)
		}
	}
}

type doneSink struct {
	mu   sync.Mutex
	done []string
	errs int
}

func (s *doneSink) Audio(string, []byte)     {}
func (s *doneSink) Words(string, []tts.Word) {}
func (s *doneSink) Done(id string) {
	s.mu.Lock()
	s.done = append(s.done, id)
	s.mu.Unlock()
}
func (s *doneSink) Error(error, bool) {
	s.mu.Lock()
	s.errs++
	s.mu.Unlock()
}

func TestPlivoTTSFailedFirstSpeakStillOpensTheContext(t *testing.T) {
	fake := &fakePlivo{hold: true}
	s := NewTTSService(TTSConfig{AuthID: "MA1", AuthToken: "tok", URL: fake.serve(t)})
	if err := s.Speak("c1", "first"); err == nil {
		t.Fatal("speak before connect succeeded")
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := s.Connect(ctx, &doneSink{}); err != nil {
		t.Fatal(err)
	}
	defer s.Disconnect(false)
	if err := s.Speak("c1", "second"); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "text sent", func() bool { return len(fake.received()) == 1 })
	if msg := fake.received()[0]; msg["voice_id"] != DefaultVoice || msg["text"] != "second" {
		t.Fatalf("first message sent for the context = %v", msg)
	}
}

func TestPlivoTTSContextErrorEndsTheContext(t *testing.T) {
	s := NewTTSService(TTSConfig{AuthID: "MA1", AuthToken: "tok"})
	s.opened["c1"] = true
	sink := &doneSink{}
	s.onMessage(sink, websocket.TextMessage, []byte(`{"type":"error","context_id":"c1","code":400,"message":"bad text","api_id":"a1"}`))
	if sink.errs != 1 || len(sink.done) != 1 || sink.done[0] != "c1" || s.opened["c1"] {
		t.Fatalf("errors=%d done=%v opened=%v", sink.errs, sink.done, s.opened["c1"])
	}
}
