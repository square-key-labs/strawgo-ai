package waitreassurance

import (
	"context"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/pipeline"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	"github.com/square-key-labs/strawgo-ai/src/processors/aggregators"
	"github.com/square-key-labs/strawgo-ai/src/services/llmservice"
	completion "github.com/square-key-labs/strawgo-ai/src/turns/user_stop/llm_turn_completion"
)

type sink struct {
	mu     sync.Mutex
	frames []frames.Frame
}

func (s *sink) ProcessFrame(context.Context, frames.Frame, frames.FrameDirection) error { return nil }
func (s *sink) PushFrame(frames.Frame, frames.FrameDirection) error                     { return nil }
func (s *sink) Link(processors.FrameProcessor)                                          {}
func (s *sink) SetPrev(processors.FrameProcessor)                                       {}
func (s *sink) Start(context.Context) error                                             { return nil }
func (s *sink) Stop() error                                                             { return nil }
func (s *sink) Name() string                                                            { return "sink" }

func (s *sink) QueueFrame(f frames.Frame, _ frames.FrameDirection) error {
	s.mu.Lock()
	s.frames = append(s.frames, f)
	s.mu.Unlock()
	return nil
}

func (s *sink) all() []frames.Frame {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]frames.Frame(nil), s.frames...)
}

func (s *sink) waitFor(t *testing.T, desc string, match func(frames.Frame) bool) frames.Frame {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		for _, f := range s.all() {
			if match(f) {
				return f
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", desc)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

type tokens struct {
	mu       sync.Mutex
	reply    []string
	settings llm.Settings
}

func (p *tokens) Name() string { return "fake" }

func (p *tokens) Stream(_ context.Context, _ llm.Snapshot, settings llm.Settings, emit func(llm.Event)) error {
	p.mu.Lock()
	p.settings = settings
	reply := p.reply
	p.mu.Unlock()
	for _, tok := range reply {
		emit(llm.TextDelta{Text: tok})
	}
	return nil
}

type bot struct {
	provider  *tokens
	svc       *llmservice.Service
	down, up  *sink
	responses int
}

func startBot(t *testing.T, exts ...llmservice.Extension) *bot {
	t.Helper()
	b := &bot{provider: &tokens{}, down: &sink{}, up: &sink{}}
	b.svc = llmservice.New(b.provider, llmservice.WithSettings(llm.Settings{SystemInstruction: "Be brief."}))
	for _, ext := range exts {
		if err := b.svc.AddExtension(ext); err != nil {
			t.Fatal(err)
		}
	}
	b.svc.Link(b.down)
	b.svc.SetPrev(b.up)
	if err := b.svc.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = b.svc.Stop() })
	_ = b.svc.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	return b
}

func (b *bot) reply(t *testing.T, toks ...string) []frames.Frame {
	t.Helper()
	b.provider.mu.Lock()
	b.provider.reply = toks
	b.provider.mu.Unlock()
	before := len(b.down.all())
	_ = b.svc.QueueFrame(frames.NewLLMContextFrame(llm.NewContext(llm.User("hi"))), frames.Downstream)
	b.responses++
	n := b.responses
	b.down.waitFor(t, "response end", func(frames.Frame) bool {
		ends := 0
		for _, f := range b.down.all() {
			if _, ok := f.(*frames.LLMFullResponseEndFrame); ok {
				ends++
			}
		}
		return ends >= n
	})
	return b.down.all()[before:]
}

func spoken(fs []frames.Frame) string {
	var b strings.Builder
	for _, f := range fs {
		if t, ok := f.(*frames.LLMTextFrame); ok && !t.SkipTTS {
			b.WriteString(t.Text)
		}
	}
	return b.String()
}

func silentMarkers(fs []frames.Frame) int {
	n := 0
	for _, f := range fs {
		if m, ok := f.(*frames.LLMMarkerResponseFrame); ok && m.Kind == "silent" && m.Marker == SilentMark {
			n++
		}
	}
	return n
}

func TestStartSetsTheWaitingTimeoutAndAddsTheInstruction(t *testing.T) {
	b := startBot(t, New(Config{Interval: 7 * time.Second}))
	b.up.waitFor(t, "waiting timeout update", func(f frames.Frame) bool {
		u, ok := f.(*frames.UserWaitingTimeoutUpdateFrame)
		return ok && u.Timeout == 7*time.Second
	})
	b.reply(t, "ok")
	b.provider.mu.Lock()
	instruction := b.provider.settings.SystemInstruction
	b.provider.mu.Unlock()
	if !strings.HasPrefix(instruction, "Be brief.\n\nWhile background work") || !strings.Contains(instruction, "with exactly ∅ to") || strings.Contains(instruction, "{mark}") {
		t.Fatalf("instruction = %q", instruction)
	}
}

func TestUserWaitingAsksTheModel(t *testing.T) {
	b := startBot(t, New(Config{}))
	_ = b.svc.QueueFrame(frames.NewUserWaitingFrame(12400*time.Millisecond), frames.Downstream)
	f := b.down.waitFor(t, "the prompt", func(f frames.Frame) bool {
		_, ok := f.(*frames.LLMMessagesAppendFrame)
		return ok
	}).(*frames.LLMMessagesAppendFrame)
	if !f.RunLLM || len(f.Messages) != 1 || f.Messages[0].Role != llm.RoleDeveloper {
		t.Fatalf("prompt frame = %+v", f)
	}
	if text := f.Messages[0].Text(); !strings.HasPrefix(text, "The user is waiting on background work") || !strings.Contains(text, "about 12 seconds") {
		t.Fatalf("prompt = %q", text)
	}
}

func TestSilentReplyIsDropped(t *testing.T) {
	cases := []struct {
		name   string
		toks   []string
		said   string
		silent bool
	}{
		{"mark alone", []string{"∅"}, "", true},
		{"mark after spaces, then more", []string{" ", " ∅", " nothing to add"}, "", true},
		{"mark split across tokens", []string{"\xe2\x88", "\x85"}, "", true},
		{"a reassurance", []string{" ", "Still", " working on it."}, " Still working on it.", false},
		{"a mark later in the reply", []string{"Still ∅"}, "Still ∅", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := startBot(t, New(Config{}))
			fs := b.reply(t, tc.toks...)
			if got := spoken(fs); got != tc.said {
				t.Fatalf("said %q, want %q", got, tc.said)
			}
			want := 0
			if tc.silent {
				want = 1
			}
			if got := silentMarkers(fs); got != want {
				t.Fatalf("downstream silent markers = %d", got)
			}
			if tc.silent {
				b.up.waitFor(t, "upstream silent marker", func(f frames.Frame) bool { return silentMarkers([]frames.Frame{f}) == 1 })
			}
			if next := b.reply(t, "Hello."); spoken(next) != "Hello." {
				t.Fatalf("next reply said %q", spoken(next))
			}
		})
	}
}

func TestReplyThatOnlyStartsLikeTheMarkIsSpoken(t *testing.T) {
	b := startBot(t, New(Config{SilentMark: "[silent]"}))
	if got := spoken(b.reply(t, "[", "s")); got != "[s" {
		t.Fatalf("said %q, want %q", got, "[s")
	}
	if next := b.reply(t, "Hello."); spoken(next) != "Hello." {
		t.Fatalf("next reply said %q", spoken(next))
	}
}

func TestSilentReplyAfterTurnCompletionMarker(t *testing.T) {
	b := startBot(t, New(Config{}), completion.New(completion.DefaultConfig()))
	fs := b.reply(t, "✓ ", "∅")
	if got := spoken(fs); got != "" {
		t.Fatalf("said %q", got)
	}
	if silentMarkers(fs) != 1 {
		t.Fatal("silent reply not reported")
	}
}

func TestInterruptionResetsTheReading(t *testing.T) {
	ext := New(Config{})
	ext.FilterPushFrame(frames.NewLLMFullResponseStartFrame(), frames.Downstream)
	if out := ext.FilterPushFrame(frames.NewLLMTextFrame("∅"), frames.Downstream); len(out) != 1 {
		t.Fatalf("silent reply out = %v", out)
	}
	ext.ProcessFrame(frames.NewInterruptionFrame(), frames.Downstream)
	out := ext.FilterPushFrame(frames.NewLLMTextFrame("Hi"), frames.Downstream)
	if len(out) != 1 || spoken(out) != "Hi" {
		t.Fatalf("after interruption out = %v", out)
	}
}

type counted struct {
	tokens
	calls atomic.Int32
}

func (p *counted) Stream(ctx context.Context, snap llm.Snapshot, settings llm.Settings, emit func(llm.Event)) error {
	p.calls.Add(1)
	return p.tokens.Stream(ctx, snap, settings, emit)
}

func TestSilentWaitInAPipelineStartsTheIntervalOver(t *testing.T) {
	provider := &counted{tokens: tokens{reply: []string{"∅"}}}
	svc := llmservice.New(provider)
	if err := svc.AddExtension(New(Config{Interval: 40 * time.Millisecond})); err != nil {
		t.Fatal(err)
	}
	conversation := llm.NewContext(llm.User("book it"))
	pair := aggregators.NewContextAggregatorPair(conversation, aggregators.ContextAggregatorPairParams{})
	cfg := pipeline.DefaultPipelineTaskConfig()
	cfg.CancelOnIdleTimeout = false
	task := pipeline.NewPipelineTaskWithConfig(pipeline.NewPipeline([]processors.FrameProcessor{pair.User(), svc, pair.Assistant()}), cfg)
	var mu sync.Mutex
	var up []frames.Frame
	task.OnFrameReachedUpstream(func(f frames.Frame) {
		mu.Lock()
		up = append(up, f)
		mu.Unlock()
	})
	done := make(chan struct{})
	go func() {
		_ = task.Run(context.Background())
		close(done)
	}()
	t.Cleanup(func() {
		_ = task.QueueFrame(frames.NewEndFrame())
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			task.Cancel()
			<-done
		}
	})
	time.Sleep(20 * time.Millisecond)
	_ = task.QueueFrame(frames.NewBackgroundWorkStartedFrame("job"))
	_ = task.QueueFrame(frames.NewBotStoppedSpeakingFrame())

	deadline := time.Now().Add(2 * time.Second)
	for provider.calls.Load() < 2 {
		if time.Now().After(deadline) {
			t.Fatalf("the model was asked %d times", provider.calls.Load())
		}
		time.Sleep(5 * time.Millisecond)
	}
	prompts, said := 0, 0
	for _, m := range conversation.Messages() {
		switch {
		case m.Role == llm.RoleDeveloper && strings.HasPrefix(m.Text(), "The user is waiting"):
			prompts++
		case m.Role == llm.RoleAssistant:
			said++
		}
	}
	if prompts < 2 || said != 0 {
		t.Fatalf("prompts %d, assistant messages %d", prompts, said)
	}
	mu.Lock()
	defer mu.Unlock()
	if silentMarkers(up) == 0 {
		t.Fatal("the silent decision did not reach the start of the pipeline")
	}
}

func TestSilentMarkerCopiesAreBroadcastSiblings(t *testing.T) {
	b := startBot(t, New(Config{}))
	fs := b.reply(t, "∅")
	var down *frames.LLMMarkerResponseFrame
	for _, f := range fs {
		if m, ok := f.(*frames.LLMMarkerResponseFrame); ok {
			down = m
		}
	}
	if down == nil {
		t.Fatal("no downstream marker")
	}
	up := b.up.waitFor(t, "upstream marker", func(f frames.Frame) bool {
		_, ok := f.(*frames.LLMMarkerResponseFrame)
		return ok
	})
	if down.GetBroadcastSiblingID() != strconv.FormatUint(up.ID(), 10) || up.GetBroadcastSiblingID() != strconv.FormatUint(down.ID(), 10) {
		t.Fatalf("siblings down=%q up=%q", down.GetBroadcastSiblingID(), up.GetBroadcastSiblingID())
	}
}
