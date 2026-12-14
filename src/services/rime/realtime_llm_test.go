package rime

import (
	"context"
	"encoding/base64"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/processors"
)

type prismCollector struct {
	ch chan frames.Frame
}

func (c *prismCollector) ProcessFrame(ctx context.Context, f frames.Frame, d frames.FrameDirection) error {
	return c.QueueFrame(f, d)
}
func (c *prismCollector) QueueFrame(f frames.Frame, _ frames.FrameDirection) error {
	select {
	case c.ch <- f:
	default:
	}
	return nil
}
func (c *prismCollector) PushFrame(f frames.Frame, d frames.FrameDirection) error {
	return c.QueueFrame(f, d)
}
func (c *prismCollector) Link(processors.FrameProcessor)    {}
func (c *prismCollector) SetPrev(processors.FrameProcessor) {}
func (c *prismCollector) Start(context.Context) error       { return nil }
func (c *prismCollector) Stop() error                       { return nil }
func (c *prismCollector) Name() string                      { return "collector" }

func waitFrame[T frames.Frame](t *testing.T, c *prismCollector, match func(T) bool) T {
	t.Helper()
	deadline := time.After(2 * time.Second)
	for {
		select {
		case f := <-c.ch:
			if v, ok := f.(T); ok && (match == nil || match(v)) {
				return v
			}
		case <-deadline:
			var zero T
			t.Fatalf("no %T", zero)
			return zero
		}
	}
}

type prismServer struct {
	t      *testing.T
	srv    *httptest.Server
	mu     sync.Mutex
	conn   *websocket.Conn
	header http.Header
	msgs   chan map[string]any
	open   chan struct{}
}

func newPrismServer(t *testing.T) *prismServer {
	t.Helper()
	p := &prismServer{t: t, msgs: make(chan map[string]any, 512), open: make(chan struct{}, 4)}
	up := websocket.Upgrader{}
	p.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := up.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		p.mu.Lock()
		p.conn, p.header = conn, r.Header.Clone()
		p.mu.Unlock()
		p.open <- struct{}{}
		for {
			var m map[string]any
			if err := conn.ReadJSON(&m); err != nil {
				return
			}
			p.msgs <- m
		}
	}))
	t.Cleanup(p.srv.Close)
	return p
}

func (p *prismServer) url() string {
	return "ws" + strings.TrimPrefix(p.srv.URL, "http") + "/v1/realtime"
}

func (p *prismServer) send(m map[string]any) {
	p.t.Helper()
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.conn.WriteJSON(m); err != nil {
		p.t.Fatalf("write: %v", err)
	}
}

func (p *prismServer) next(kind string) map[string]any {
	p.t.Helper()
	deadline := time.After(2 * time.Second)
	for {
		select {
		case m := <-p.msgs:
			if m["type"] == kind {
				return m
			}
		case <-deadline:
			p.t.Fatalf("no %s", kind)
			return nil
		}
	}
}

func (p *prismServer) none(kind string, within time.Duration) {
	p.t.Helper()
	deadline := time.After(within)
	for {
		select {
		case m := <-p.msgs:
			if m["type"] == kind {
				p.t.Fatalf("unexpected %s: %v", kind, m)
			}
		case <-deadline:
			return
		}
	}
}

type prismHarness struct {
	server     *prismServer
	svc        *RealtimeLLMService
	down, up   *prismCollector
	setupEvent map[string]any
}

func newPrismHarness(t *testing.T, cfg RealtimeConfig) *prismHarness {
	t.Helper()
	server := newPrismServer(t)
	cfg.Endpoint = server.url()
	svc := NewRealtimeLLMService(cfg)
	h := &prismHarness{server: server, svc: svc, down: &prismCollector{ch: make(chan frames.Frame, 512)}, up: &prismCollector{ch: make(chan frames.Frame, 512)}}
	svc.Link(h.down)
	svc.SetPrev(h.up)
	start := frames.NewStartFrameWithConfig(true, frames.NewStartFrame().TurnStrategies)
	start.EnableUsageMetrics = true
	svc.HandleStartFrame(start)
	if err := svc.HandleFrame(context.Background(), start, frames.Downstream); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = svc.Stop() })
	select {
	case <-server.open:
	case <-time.After(2 * time.Second):
		t.Fatal("no connection")
	}
	server.send(map[string]any{"type": "session.created", "event_id": "e0", "session": map[string]any{"id": "sess_1"}})
	h.setupEvent = server.next("session.update")
	server.send(map[string]any{"type": "session.updated", "prism_request_event_id": h.setupEvent["event_id"], "session": map[string]any{"id": "sess_1"}})
	deadline := time.Now().Add(2 * time.Second)
	for {
		svc.mu.Lock()
		configured := svc.configured
		svc.mu.Unlock()
		if configured {
			return h
		}
		if time.Now().After(deadline) {
			t.Fatal("session never configured")
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func (h *prismHarness) frame(t *testing.T, f frames.Frame, d frames.FrameDirection) {
	t.Helper()
	if err := h.svc.HandleFrame(context.Background(), f, d); err != nil {
		t.Fatal(err)
	}
}

func TestRimeRealtimeSessionSetup(t *testing.T) {
	silence := 300
	h := newPrismHarness(t, RealtimeConfig{
		APIKey:            "rk",
		RequestID:         "req-1",
		SystemInstruction: "Be brief.",
		Voice:             "astra",
		Speed:             1.1,
		Tools:             llm.Tools{Functions: []llm.FunctionSchema{{Name: "lookup", Description: "look", Properties: map[string]any{"q": map[string]any{"type": "string"}}}}},
		ToolFillers:       map[string]PrismFiller{"lookup": {Type: "text", Text: "One moment."}},
		TurnDetection: RealtimeTurnDetection{
			Eagerness:             "high",
			EndOfTurnTimeoutMs:    2000,
			EndOfTurnMinSilenceMs: &silence,
			InterruptMinWords:     2,
			AcknowledgmentPhrases: []string{"uh huh"},
		},
		TruncationRetentionRatio: 0.5,
	})
	h.server.mu.Lock()
	header := h.server.header
	h.server.mu.Unlock()
	if header.Get("Authorization") != "Bearer rk" || header.Get("x-request-id") != "req-1" {
		t.Fatalf("headers = %v", header)
	}
	if id, _ := h.setupEvent["event_id"].(string); !strings.HasPrefix(id, "evt_") {
		t.Fatalf("event_id = %v", h.setupEvent["event_id"])
	}
	s := h.setupEvent["session"].(map[string]any)
	if s["input_audio_format"] != "pcm16" || s["voice"] != "astra" || s["instructions"] != "Be brief." || s["speed"] != 1.1 {
		t.Fatalf("session = %v", s)
	}
	if mods, _ := s["modalities"].([]any); len(mods) != 2 || mods[0] != "text" || mods[1] != "audio" {
		t.Fatalf("modalities = %v", s["modalities"])
	}
	td := s["turn_detection"].(map[string]any)
	if td["interrupt_response"] != true || td["eagerness"] != "high" || td["prism_end_of_turn_timeout_ms"] != float64(2000) ||
		td["end_of_turn_min_silence_ms"] != float64(300) || td["interrupt_min_words"] != float64(2) {
		t.Fatalf("turn_detection = %v", td)
	}
	if acks, _ := td["acknowledgment_phrases"].([]any); len(acks) != 1 || acks[0] != "uh huh" {
		t.Fatalf("acknowledgment_phrases = %v", td["acknowledgment_phrases"])
	}
	if _, set := td["interrupt_phrases"]; set {
		t.Fatalf("unset interrupt_phrases must be left to the server: %v", td)
	}
	if tr := s["truncation"].(map[string]any); tr["type"] != "retention_ratio" || tr["retention_ratio"] != 0.5 {
		t.Fatalf("truncation = %v", tr)
	}
	tools := s["tools"].([]any)
	tool := tools[0].(map[string]any)
	fn := tool["function"].(map[string]any)
	filler := tool["prism_filler"].(map[string]any)
	if len(tools) != 1 || tool["type"] != "function" || fn["name"] != "lookup" || fn["description"] != "look" || filler["type"] != "text" || filler["text"] != "One moment." {
		t.Fatalf("tools = %v", tools)
	}
	if params := fn["parameters"].(map[string]any); params["type"] != "object" {
		t.Fatalf("parameters = %v", params)
	}
}

func TestRimeRealtimeOpensWithContextThenRepliesWhenReady(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	c := llm.NewContext(llm.System("Be kind."), llm.User("hi"), llm.Assistant("hello"), llm.Developer("note"))
	h.frame(t, frames.NewLLMContextFrame(c), frames.Downstream)
	for _, want := range [][2]string{{"system", "Be kind."}, {"user", "hi"}, {"assistant", "hello"}, {"system", "note"}} {
		item := h.server.next("conversation.item.create")["item"].(map[string]any)
		if item["type"] != "message" || item["role"] != want[0] || item["text"] != want[1] {
			t.Fatalf("item = %v, want %v", item, want)
		}
	}
	h.server.none("response.create", 150*time.Millisecond)
	h.server.send(map[string]any{"type": "prism.typed_input.ready"})
	create := h.server.next("response.create")
	meta := create["response"].(map[string]any)["metadata"].(map[string]any)
	if meta["prism_cause"] != "proactive" {
		t.Fatalf("response.create = %v", create)
	}
}

func TestRimeRealtimeAudioAndReply(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.frame(t, frames.NewAudioFrame(make([]byte, 1920), 24000, 1), frames.Downstream)
	var total int
	for total < 1280 {
		msg := h.server.next("input_audio_buffer.append")
		data, _ := base64.StdEncoding.DecodeString(msg["audio"].(string))
		if len(data) > 1280 {
			t.Fatalf("append of %d bytes exceeds 40 ms", len(data))
		}
		total += len(data)
	}
	if total != 1280 {
		t.Fatalf("24 kHz audio must be resampled to 16 kHz: %d bytes", total)
	}

	out := []byte{1, 2, 3, 4}
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.output_item.added", "response_id": "resp_1", "output_index": 0, "item": map[string]any{"type": "message", "id": "item_1"}})
	h.server.send(map[string]any{"type": "response.text.delta", "response_id": "resp_1", "item_id": "item_1", "output_index": 0, "content_index": 0, "delta": "Hi there"})
	h.server.send(map[string]any{"type": "response.audio.delta", "response_id": "resp_1", "item_id": "item_1", "output_index": 0, "content_index": 0, "delta": base64.StdEncoding.EncodeToString(out)})
	h.server.send(map[string]any{"type": "conversation.item.input_audio_transcription.completed", "item_id": "in_1", "transcript": "hello bot"})
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "completed", "usage": map[string]any{"input_tokens": 5, "output_tokens": 6, "total_tokens": 11, "context_window": 100}}})

	waitFrame[*frames.LLMFullResponseStartFrame](t, h.down, nil)
	waitFrame(t, h.down, func(f *frames.TTSTextFrame) bool { return f.Text == "Hi there" })
	audio := waitFrame[*frames.TTSAudioFrame](t, h.down, nil)
	if string(audio.Data) != string(out) || audio.SampleRate != 24000 {
		t.Fatalf("audio = %v @ %d", audio.Data, audio.SampleRate)
	}
	waitFrame[*frames.LLMFullResponseEndFrame](t, h.down, nil)
	waitFrame(t, h.down, func(f *frames.MetricsFrame) bool {
		for _, d := range f.Data {
			if u, ok := d.(frames.LLMUsageMetricsData); ok && u.Value.PromptTokens == 5 && u.Value.CompletionTokens == 6 && u.Value.TotalTokens == 11 {
				return true
			}
		}
		return false
	})
	if tr := waitFrame[*frames.TranscriptionFrame](t, h.up, nil); tr.Text != "hello bot" {
		t.Fatalf("transcript = %q", tr.Text)
	}
}

func TestRimeRealtimeToolCallContinuesTheRound(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.frame(t, frames.NewLLMContextFrame(llm.NewContext(llm.User("weather?"))), frames.Downstream)
	h.svc.RegisterFunction("weather", func(ctx context.Context, p llm.FunctionCallParams) (llm.FunctionResult, error) {
		return llm.FunctionResult{Value: map[string]any{"city": p.Arguments["city"], "sky": "clear"}}, nil
	})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.function_call_arguments.done", "response_id": "resp_1", "item_id": "fc_1", "call_id": "call_1", "name": "weather", "arguments": `{"city":"Pune"}`})
	result := h.server.next("conversation.item.create")
	for result["item"].(map[string]any)["type"] != "function_call_output" {
		result = h.server.next("conversation.item.create")
	}
	item := result["item"].(map[string]any)
	if item["call_id"] != "call_1" || item["output"] != `{"city":"Pune","sky":"clear"}` {
		t.Fatalf("result = %v", item)
	}
	h.server.none("response.create", 150*time.Millisecond)
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "completed"}})
	create := h.server.next("response.create")
	meta := create["response"].(map[string]any)["metadata"].(map[string]any)
	if meta["prism_cause"] != "tool_continuation" || meta["prism_parent_response_id"] != "resp_1" {
		t.Fatalf("continuation = %v", create)
	}
}

func TestRimeRealtimeInterruptionCancelsAndTruncates(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.output_item.added", "response_id": "resp_1", "output_index": 0, "item": map[string]any{"type": "message", "id": "item_1"}})
	h.server.send(map[string]any{"type": "response.audio.delta", "response_id": "resp_1", "item_id": "item_1", "output_index": 0, "content_index": 0, "delta": base64.StdEncoding.EncodeToString(make([]byte, 48000))})
	waitFrame[*frames.TTSAudioFrame](t, h.down, nil)
	h.frame(t, frames.NewInterruptionFrame(), frames.Downstream)
	cancel := h.server.next("response.cancel")
	if cancel["response_id"] != "resp_1" {
		t.Fatalf("cancel = %v", cancel)
	}
	trunc := h.server.next("conversation.item.truncate")
	if trunc["item_id"] != "item_1" || trunc["content_index"] != float64(0) || trunc["audio_end_ms"].(float64) > 1000 {
		t.Fatalf("truncate = %v", trunc)
	}
}

func TestRimeRealtimeSettingsUpdates(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.frame(t, frames.NewLLMUpdateSettingsFrame(llm.Settings{
		SystemInstruction: "Now speak Hindi.",
		Extra: map[string]any{
			"voice":               "luna",
			"speed":               0.9,
			"interrupt_on_speech": false,
			"interrupt_phrases":   []string{"stop"},
		},
	}), frames.Downstream)
	s := h.server.next("session.update")["session"].(map[string]any)
	td := s["turn_detection"].(map[string]any)
	if s["instructions"] != "Now speak Hindi." || s["voice"] != "luna" || s["speed"] != 0.9 || td["interrupt_response"] != false {
		t.Fatalf("update = %v", s)
	}
	if phrases, _ := td["interrupt_phrases"].([]any); len(phrases) != 1 || phrases[0] != "stop" {
		t.Fatalf("interrupt_phrases = %v", td["interrupt_phrases"])
	}
	h.frame(t, frames.NewLLMSetToolsFrame(llm.Tools{Functions: []llm.FunctionSchema{{Name: "hangup", Description: "end call"}}}), frames.Downstream)
	tools := h.server.next("session.update")["session"].(map[string]any)["tools"].([]any)
	if len(tools) != 1 || tools[0].(map[string]any)["function"].(map[string]any)["name"] != "hangup" {
		t.Fatalf("tools = %v", tools)
	}
}

func TestRimeRealtimeAppendedMessagesAnsweredWhenContextComesBack(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	c := llm.NewContext(llm.User("hi"))
	h.frame(t, frames.NewLLMContextFrame(c), frames.Downstream)
	h.server.next("conversation.item.create")
	h.server.send(map[string]any{"type": "prism.typed_input.ready"})
	h.server.next("response.create")
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "completed"}})
	waitFrame[*frames.LLMFullResponseEndFrame](t, h.down, nil)
	h.server.send(map[string]any{"type": "prism.typed_input.ready"})

	appended := []llm.Message{llm.User("what time is it")}
	h.frame(t, frames.NewLLMMessagesAppendFrame(appended, true), frames.Downstream)
	item := h.server.next("conversation.item.create")["item"].(map[string]any)
	if item["role"] != "user" || item["text"] != "what time is it" {
		t.Fatalf("item = %v", item)
	}
	h.server.none("response.create", 150*time.Millisecond)
	c.Add(appended...)
	h.frame(t, frames.NewLLMContextFrame(c), frames.Upstream)
	h.server.next("response.create")
}

func drain(c *prismCollector) {
	for {
		select {
		case <-c.ch:
		default:
			return
		}
	}
}

func audioDelta(resp, item string, n int) map[string]any {
	return map[string]any{"type": "response.audio.delta", "response_id": resp, "item_id": item, "output_index": 0, "content_index": 0, "delta": base64.StdEncoding.EncodeToString(make([]byte, n))}
}

func noFrame[T frames.Frame](t *testing.T, c *prismCollector, within time.Duration, what string) {
	t.Helper()
	deadline := time.After(within)
	for {
		select {
		case f := <-c.ch:
			if _, ok := f.(T); ok {
				t.Fatalf("%s: got %T", what, f)
			}
		case <-deadline:
			return
		}
	}
}

func TestRimeRealtimeStaleAudioAfterInterruptionFrame(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.output_item.added", "response_id": "resp_1", "output_index": 0, "item": map[string]any{"type": "message", "id": "item_1"}})
	h.server.send(audioDelta("resp_1", "item_1", 4800))
	waitFrame[*frames.TTSAudioFrame](t, h.down, nil)
	h.frame(t, frames.NewInterruptionFrame(), frames.Downstream)
	h.server.next("response.cancel")
	h.server.next("conversation.item.truncate")
	drain(h.down)
	h.server.send(audioDelta("resp_1", "item_1", 4800))
	h.server.send(map[string]any{"type": "response.text.delta", "response_id": "resp_1", "item_id": "item_1", "output_index": 0, "content_index": 0, "delta": "stale"})
	noFrame[*frames.TTSAudioFrame](t, h.down, 300*time.Millisecond, "audio of cancelled response after interruption")
}

func TestRimeRealtimeStaleAudioAfterSpeechStarted(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.output_item.added", "response_id": "resp_1", "output_index": 0, "item": map[string]any{"type": "message", "id": "item_1"}})
	h.server.send(audioDelta("resp_1", "item_1", 4800))
	waitFrame[*frames.TTSAudioFrame](t, h.down, nil)
	h.server.send(map[string]any{"type": "input_audio_buffer.speech_started", "item_id": "u1", "audio_start_ms": 0})
	waitFrame[*frames.UserStartedSpeakingFrame](t, h.down, nil)
	drain(h.down)
	h.server.send(audioDelta("resp_1", "item_1", 4800))
	noFrame[*frames.TTSAudioFrame](t, h.down, 300*time.Millisecond, "audio of interrupted response after speech_started")
}

func TestRimeRealtimeToolCallOfInterruptedResponseStillRuns(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	ran := make(chan struct{}, 1)
	h.svc.RegisterFunction("transfer", func(ctx context.Context, p llm.FunctionCallParams) (llm.FunctionResult, error) {
		ran <- struct{}{}
		return llm.FunctionResult{Value: "ok"}, nil
	})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	waitFrame[*frames.LLMFullResponseStartFrame](t, h.down, nil)
	h.frame(t, frames.NewInterruptionFrame(), frames.Downstream)
	h.server.next("response.cancel")
	h.server.send(map[string]any{"type": "response.function_call_arguments.done", "response_id": "resp_1", "item_id": "fc_1", "call_id": "call_1", "name": "transfer", "arguments": `{}`})
	select {
	case <-ran:
		t.Fatal("tool call from a response cancelled by interruption was executed")
	case <-time.After(300 * time.Millisecond):
	}
}

func TestRimeRealtimeContextToolsAfterSetupNeverSent(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	c := llm.NewContext(llm.User("hi"))
	c.SetTools(llm.Tools{Functions: []llm.FunctionSchema{{Name: "weather", Description: "w"}}})
	h.frame(t, frames.NewLLMContextFrame(c), frames.Downstream)
	deadline := time.After(500 * time.Millisecond)
	for {
		select {
		case m := <-h.server.msgs:
			if m["type"] == "session.update" {
				if tools, _ := m["session"].(map[string]any)["tools"].([]any); len(tools) == 1 {
					return
				}
			}
		case <-deadline:
			t.Fatalf("context tools never sent to Prism; setup tools were %v", h.setupEvent["session"].(map[string]any)["tools"])
		}
	}
}

func (h *prismHarness) reconnect(t *testing.T) {
	t.Helper()
	h.server.mu.Lock()
	old := h.server.conn
	h.server.mu.Unlock()
	_ = old.Close()
	select {
	case <-h.server.open:
	case <-time.After(3 * time.Second):
		t.Fatal("no reconnect")
	}
	drainMsgs(h.server)
	h.server.send(map[string]any{"type": "session.created", "event_id": "e0", "session": map[string]any{"id": "sess_2"}})
	setup := h.server.next("session.update")
	h.server.send(map[string]any{"type": "session.updated", "prism_request_event_id": setup["event_id"], "session": map[string]any{"id": "sess_2"}})
}

func drainMsgs(p *prismServer) {
	for {
		select {
		case <-p.msgs:
		default:
			return
		}
	}
}

func TestRimeRealtimeReconnectLosesInFlightToolResult(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	c := llm.NewContext(llm.User("weather?"))
	h.frame(t, frames.NewLLMContextFrame(c), frames.Downstream)
	release := make(chan struct{})
	h.svc.RegisterFunction("weather", func(ctx context.Context, p llm.FunctionCallParams) (llm.FunctionResult, error) {
		<-release
		return llm.FunctionResult{Value: "sunny"}, nil
	})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.function_call_arguments.done", "response_id": "resp_1", "item_id": "fc_1", "call_id": "call_1", "name": "weather", "arguments": `{}`})
	waitFrame[*frames.FunctionCallInProgressFrame](t, h.down, nil)
	c.Add(llm.ToolCalls(llm.ToolCallPart{ID: "call_1", Name: "weather", Arguments: []byte(`{}`)}))
	h.reconnect(t)
	h.server.next("conversation.item.create")
	time.Sleep(100 * time.Millisecond)
	close(release)
	waitFrame[*frames.FunctionCallResultFrame](t, h.down, nil)
	c.Add(llm.ToolResult("call_1", "weather", "sunny"))
	h.frame(t, frames.NewLLMContextFrame(c), frames.Upstream)
	h.server.send(map[string]any{"type": "prism.typed_input.ready"})
	deadline := time.After(700 * time.Millisecond)
	var seen []any
	for {
		select {
		case m := <-h.server.msgs:
			seen = append(seen, m["type"])
			if m["type"] == "conversation.item.create" {
				it := m["item"].(map[string]any)
				seen = append(seen, it["type"])
				if it["type"] == "function_call_output" {
					t.Logf("sent: %v", seen)
					return
				}
			}
		case <-deadline:
			t.Fatalf("tool result finished after reconnect never reached the new session and no reply was requested; client sent %v", seen)
		}
	}
}

func TestRimeRealtimeReconnectReplay(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	c := llm.NewContext(llm.System("sys"), llm.User("hi"))
	h.frame(t, frames.NewLLMContextFrame(c), frames.Downstream)
	h.server.next("conversation.item.create")
	h.server.next("conversation.item.create")
	h.frame(t, frames.NewLLMMessagesAppendFrame([]llm.Message{llm.User("extra")}, true), frames.Downstream)
	h.server.next("conversation.item.create")
	c.Add(llm.User("extra"))
	h.reconnect(t)
	var texts []any
	deadline := time.After(400 * time.Millisecond)
loop:
	for {
		select {
		case m := <-h.server.msgs:
			if m["type"] == "conversation.item.create" {
				texts = append(texts, m["item"].(map[string]any)["text"])
			} else {
				texts = append(texts, "<"+m["type"].(string)+">")
			}
		case <-deadline:
			break loop
		}
	}
	t.Logf("replayed after reconnect: %v", texts)
	if len(texts) != 3 {
		t.Fatalf("replay = %v", texts)
	}
}

func TestRimeRealtimeContinuationAfterSpeechStarted(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k", NoInterruptOnSpeech: true})
	h.frame(t, frames.NewLLMContextFrame(llm.NewContext(llm.User("weather?"))), frames.Downstream)
	release := make(chan struct{})
	h.svc.RegisterFunction("weather", func(ctx context.Context, p llm.FunctionCallParams) (llm.FunctionResult, error) {
		<-release
		return llm.FunctionResult{Value: "sunny"}, nil
	})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.function_call_arguments.done", "response_id": "resp_1", "item_id": "fc_1", "call_id": "call_1", "name": "weather", "arguments": `{}`})
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "completed"}})
	h.server.send(map[string]any{"type": "input_audio_buffer.speech_started", "item_id": "u1", "audio_start_ms": 0})
	waitFrame[*frames.UserStartedSpeakingFrame](t, h.down, nil)
	close(release)
	h.server.next("conversation.item.create")
	h.server.none("response.create", 150*time.Millisecond)
	h.server.send(map[string]any{"type": "prism.typed_input.ready"})
	create := h.server.next("response.create")["response"].(map[string]any)
	if create["metadata"].(map[string]any)["prism_cause"] != "proactive" || create["prism_call_id"] != "call_1" || create["prism_instruction"] != toolReportInstruction {
		t.Fatalf("report = %v", create)
	}
}

func TestRimeRealtimeInterimTranscriptIsCumulative(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.server.send(map[string]any{"type": "conversation.item.input_audio_transcription.delta", "item_id": "u1", "delta": "book a "})
	h.server.send(map[string]any{"type": "conversation.item.input_audio_transcription.delta", "item_id": "u1", "delta": "table"})
	waitFrame[*frames.InterimTranscriptionFrame](t, h.up, nil)
	f := waitFrame[*frames.InterimTranscriptionFrame](t, h.up, nil)
	if f.Text != "book a table" {
		t.Fatalf("second interim = %q, upstream pipecat emits cumulative %q", f.Text, "book a table")
	}
}

func TestRimeRealtimeInterimTranscriptUsesFullTranscript(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.server.send(map[string]any{"type": "conversation.item.input_audio_transcription.delta", "item_id": "u1", "delta": "", "transcript": "book a table"})
	deadline := time.After(300 * time.Millisecond)
	for {
		select {
		case f := <-h.up.ch:
			if it, ok := f.(*frames.InterimTranscriptionFrame); ok && it.Text == "book a table" {
				return
			}
		case <-deadline:
			t.Fatal("revision carrying full transcript with empty delta produced no interim frame")
		}
	}
}

func TestRimeRealtimeStaleTruncateAfterFinishedReply(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.output_item.added", "response_id": "resp_1", "output_index": 0, "item": map[string]any{"type": "message", "id": "item_1"}})
	h.server.send(audioDelta("resp_1", "item_1", 480))
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "completed"}})
	waitFrame[*frames.LLMFullResponseEndFrame](t, h.down, nil)
	time.Sleep(200 * time.Millisecond)
	h.frame(t, frames.NewBotStoppedSpeakingFrame(), frames.Upstream)
	h.server.send(map[string]any{"type": "input_audio_buffer.speech_started", "item_id": "u1", "audio_start_ms": 0})
	h.server.none("conversation.item.truncate", 300*time.Millisecond)
}

func TestRimeRealtimeResponsesLeakWhenRunLLMFalse(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	no := false
	h.svc.RegisterFunction("log", func(ctx context.Context, p llm.FunctionCallParams) (llm.FunctionResult, error) {
		return llm.FunctionResult{Value: "ok", RunLLM: &no}, nil
	})
	for i := 0; i < 5; i++ {
		id := string(rune('a' + i))
		h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_" + id}})
		h.server.send(map[string]any{"type": "response.function_call_arguments.done", "response_id": "resp_" + id, "item_id": "fc", "call_id": "call_" + id, "name": "log", "arguments": `{}`})
		h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_" + id, "status": "completed"}})
	}
	time.Sleep(300 * time.Millisecond)
	h.svc.mu.Lock()
	n := len(h.svc.responses)
	h.svc.mu.Unlock()
	if n != 0 {
		t.Fatalf("%d finished responses retained forever (run_llm=false rounds never deleted)", n)
	}
}

func TestRimeRealtimeCorrelatedCancelRefusalPushedAsError(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	waitFrame[*frames.LLMFullResponseStartFrame](t, h.down, nil)
	h.frame(t, frames.NewInterruptionFrame(), frames.Downstream)
	cancel := h.server.next("response.cancel")
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "completed"}})
	h.server.send(map[string]any{"type": "error", "error": map[string]any{"code": "response_not_active", "message": "already done", "scope": "event", "owner": map[string]any{"event_id": cancel["event_id"]}}})
	noFrame[*frames.ErrorFrame](t, h.up, 300*time.Millisecond, "refusal of a cancel that lost the race with response.done")
}

func TestRimeRealtimeRefusedContinuationReportsTheCall(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.frame(t, frames.NewLLMContextFrame(llm.NewContext(llm.User("weather?"))), frames.Downstream)
	h.svc.RegisterFunction("weather", func(ctx context.Context, p llm.FunctionCallParams) (llm.FunctionResult, error) {
		return llm.FunctionResult{Value: "sunny"}, nil
	})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.function_call_arguments.done", "response_id": "resp_1", "item_id": "fc_1", "call_id": "call_1", "name": "weather", "arguments": `{}`})
	waitFrame[*frames.FunctionCallResultFrame](t, h.down, nil)
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "completed"}})
	cont := h.server.next("response.create")
	h.server.send(map[string]any{"type": "error", "error": map[string]any{"code": "tool_continuation_unavailable", "message": "no", "scope": "event", "owner": map[string]any{"event_id": cont["event_id"]}}})
	h.server.send(map[string]any{"type": "prism.typed_input.ready"})
	create := h.server.next("response.create")["response"].(map[string]any)
	if create["metadata"].(map[string]any)["prism_cause"] != "proactive" || create["prism_call_id"] != "call_1" {
		t.Fatalf("fallback = %v", create)
	}
	noFrame[*frames.ErrorFrame](t, h.up, 150*time.Millisecond, "refused continuation")
}

func TestRimeRealtimeLateDoneOfCancelledResponseLeavesNextOneOpen(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(audioDelta("resp_1", "item_1", 960))
	waitFrame[*frames.TTSAudioFrame](t, h.down, nil)
	h.frame(t, frames.NewInterruptionFrame(), frames.Downstream)
	h.server.next("response.cancel")
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_2"}})
	h.server.send(audioDelta("resp_2", "item_2", 960))
	waitFrame[*frames.TTSAudioFrame](t, h.down, nil)
	drain(h.down)
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "cancelled"}})
	noFrame[*frames.LLMFullResponseEndFrame](t, h.down, 200*time.Millisecond, "late done of cancelled resp_1 ended resp_2")
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_2", "status": "completed"}})
	waitFrame[*frames.LLMFullResponseEndFrame](t, h.down, nil)
}

func TestRimeRealtimeAllToolOutputsSentBeforeContinuation(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	h.frame(t, frames.NewLLMContextFrame(llm.NewContext(llm.User("hi"))), frames.Downstream)
	var gate chan struct{}
	var gateMu sync.Mutex
	wait := func(ctx context.Context, p llm.FunctionCallParams) (llm.FunctionResult, error) {
		gateMu.Lock()
		g := gate
		gateMu.Unlock()
		<-g
		return llm.FunctionResult{Value: p.ToolCallID}, nil
	}
	h.svc.RegisterFunction("a", wait)
	h.svc.RegisterFunction("b", wait)
	drainMsgs(h.server)
	for i := 0; i < 100; i++ {
		resp := "resp_" + strings.Repeat("x", i+1)
		gateMu.Lock()
		gate = make(chan struct{})
		g := gate
		gateMu.Unlock()
		h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": resp}})
		h.server.send(map[string]any{"type": "response.function_call_arguments.done", "response_id": resp, "call_id": resp + "_a", "name": "a", "arguments": `{}`})
		h.server.send(map[string]any{"type": "response.function_call_arguments.done", "response_id": resp, "call_id": resp + "_b", "name": "b", "arguments": `{}`})
		h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": resp, "status": "completed"}})
		deadline := time.Now().Add(2 * time.Second)
		for {
			h.svc.mu.Lock()
			r := h.svc.responses[resp]
			ready := r != nil && r.done && len(r.calls) == 2
			h.svc.mu.Unlock()
			if ready {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("round %d: tool calls never registered", i)
			}
			time.Sleep(time.Millisecond)
		}
		close(g)
		outputs := 0
		for done := false; !done; {
			m := <-h.server.msgs
			switch m["type"] {
			case "conversation.item.create":
				if m["item"].(map[string]any)["type"] == "function_call_output" {
					outputs++
				}
			case "response.create":
				if outputs != 2 {
					t.Fatalf("round %d: response.create after %d of 2 tool outputs", i, outputs)
				}
				done = true
			}
		}
	}
}

func TestRimeRealtimeReconnectDropsAppendedContentAwaitingReply(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k"})
	c := llm.NewContext(llm.User("hello"))
	h.frame(t, frames.NewLLMContextFrame(c), frames.Downstream)
	h.server.next("conversation.item.create")
	h.server.send(map[string]any{"type": "prism.typed_input.ready"})
	h.server.next("response.create")
	h.server.send(map[string]any{"type": "response.created", "response": map[string]any{"id": "resp_1"}})
	h.server.send(map[string]any{"type": "response.done", "response": map[string]any{"id": "resp_1", "status": "completed"}})
	note := llm.User("note")
	h.frame(t, frames.NewLLMMessagesAppendFrame([]llm.Message{note}, false), frames.Downstream)
	h.server.next("conversation.item.create")
	c.Add(note)
	h.reconnect(t)
	h.server.send(map[string]any{"type": "prism.typed_input.ready"})
	h.frame(t, frames.NewLLMContextFrame(c), frames.Upstream)
	h.server.none("response.create", 250*time.Millisecond)
}

func TestRimeRealtimeRuntimeSettingsSurviveReconnect(t *testing.T) {
	h := newPrismHarness(t, RealtimeConfig{APIKey: "k", Voice: "old", Speed: 1})
	h.frame(t, frames.NewLLMUpdateSettingsFrame(llm.Settings{Extra: map[string]any{
		"voice":               "new",
		"speed":               1.25,
		"interrupt_min_words": 3,
	}}), frames.Downstream)
	h.server.next("session.update")
	h.server.mu.Lock()
	_ = h.server.conn.Close()
	h.server.mu.Unlock()
	select {
	case <-h.server.open:
	case <-time.After(3 * time.Second):
		t.Fatal("no reconnect")
	}
	h.server.send(map[string]any{"type": "session.created", "event_id": "e1", "session": map[string]any{"id": "sess_2"}})
	s := h.server.next("session.update")["session"].(map[string]any)
	td := s["turn_detection"].(map[string]any)
	if s["voice"] != "new" || s["speed"] != 1.25 || td["interrupt_min_words"] != float64(3) {
		t.Fatalf("setup after reconnect = %v", s)
	}
}
