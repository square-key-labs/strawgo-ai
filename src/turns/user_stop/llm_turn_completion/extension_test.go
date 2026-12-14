package llm_turn_completion

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	"github.com/square-key-labs/strawgo-ai/src/services/llmservice"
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

func (s *sink) waitFor(t *testing.T, match func(frames.Frame) bool) []frames.Frame {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		s.mu.Lock()
		fs := append([]frames.Frame(nil), s.frames...)
		s.mu.Unlock()
		for _, f := range fs {
			if match(f) {
				return fs
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out; got %d frames", len(fs))
		}
		time.Sleep(5 * time.Millisecond)
	}
}

type reply struct {
	mu       sync.Mutex
	text     string
	settings llm.Settings
}

func (r *reply) Name() string { return "fake" }

func (r *reply) Stream(_ context.Context, _ llm.Snapshot, settings llm.Settings, emit func(llm.Event)) error {
	r.mu.Lock()
	r.settings = settings
	text := r.text
	r.mu.Unlock()
	for _, tok := range strings.SplitAfter(text, " ") {
		emit(llm.TextDelta{Text: tok})
	}
	return nil
}

func startService(t *testing.T, text string, cfg Config) (*reply, *sink, *sink) {
	t.Helper()
	provider := &reply{text: text}
	svc := llmservice.New(provider, llmservice.WithSettings(llm.Settings{SystemInstruction: "Be brief."}))
	if err := svc.AddExtension(New(cfg)); err != nil {
		t.Fatal(err)
	}
	down, up := &sink{}, &sink{}
	svc.Link(down)
	svc.SetPrev(up)
	if err := svc.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = svc.Stop() })
	_ = svc.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = svc.QueueFrame(frames.NewLLMContextFrame(llm.NewContext(llm.User("hi"))), frames.Downstream)
	return provider, down, up
}

func isEnd(f frames.Frame) bool {
	_, ok := f.(*frames.LLMFullResponseEndFrame)
	return ok
}

func spoken(fs []frames.Frame) (said, hidden string) {
	for _, f := range fs {
		if t, ok := f.(*frames.LLMTextFrame); ok {
			if t.SkipTTS {
				hidden += t.Text
			} else {
				said += t.Text
			}
		}
	}
	return said, hidden
}

func TestExtensionOnTheService(t *testing.T) {
	cases := []struct {
		name, reply, said, hidden string
		reprompt                  bool
	}{
		{"complete", "✓ Hello there.", "Hello there.", "✓", false},
		{"incomplete short", "○", "", "○", true},
		{"incomplete long", "◐ more", "", "◐ more", true},
		{"no marker", "Hello there.", "Hello there.", "", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.IncompleteShortTimeout = 20 * time.Millisecond
			cfg.IncompleteLongTimeout = 20 * time.Millisecond
			provider, down, up := startService(t, tc.reply, cfg)
			fs := down.waitFor(t, isEnd)
			if said, hidden := spoken(fs); said != tc.said || hidden != tc.hidden {
				t.Fatalf("said %q hidden %q", said, hidden)
			}
			provider.mu.Lock()
			instruction := provider.settings.SystemInstruction
			provider.mu.Unlock()
			if instruction != "Be brief.\n\n"+strings.TrimSpace(Instructions) {
				t.Fatalf("instruction = %q", instruction)
			}
			if !tc.reprompt {
				return
			}
			up.waitFor(t, func(f frames.Frame) bool {
				a, ok := f.(*frames.LLMMessagesAppendFrame)
				return ok && a.RunLLM && len(a.Messages) == 1 && a.Messages[0].Role == llm.RoleSystem
			})
		})
	}
}

func reprompts(s *sink) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, f := range s.frames {
		if _, ok := f.(*frames.LLMMessagesAppendFrame); ok {
			n++
		}
	}
	return n
}

func TestIncompleteTimerCancelledWhenTheTurnMovesOn(t *testing.T) {
	for _, tc := range []struct {
		name  string
		frame frames.Frame
	}{
		{"user speaks", frames.NewUserStartedSpeakingFrame()},
		{"end", frames.NewEndFrame()},
		{"cancel", frames.NewCancelFrame()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.IncompleteShortTimeout = 40 * time.Millisecond
			ext := New(cfg)
			svc := llmservice.New(&reply{text: IncompleteShortMarker})
			if err := svc.AddExtension(ext); err != nil {
				t.Fatal(err)
			}
			down, up := &sink{}, &sink{}
			svc.Link(down)
			svc.SetPrev(up)
			if err := svc.Start(context.Background()); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = svc.Stop() })
			_ = svc.QueueFrame(frames.NewStartFrame(), frames.Downstream)
			_ = svc.QueueFrame(frames.NewLLMContextFrame(llm.NewContext(llm.User("uh"))), frames.Downstream)
			down.waitFor(t, isEnd)
			_ = svc.QueueFrame(tc.frame, frames.Downstream)
			down.waitFor(t, func(f frames.Frame) bool { return f == tc.frame })
			time.Sleep(100 * time.Millisecond)
			if n := reprompts(up); n != 0 {
				t.Fatalf("re-prompted %d times after %s", n, tc.name)
			}
		})
	}
}

func TestIncompleteTimerDoesNotFireIntoTheNextServiceAfterStop(t *testing.T) {
	cfg := DefaultConfig()
	cfg.IncompleteShortTimeout = 40 * time.Millisecond
	ext := New(cfg)
	first := llmservice.New(&reply{text: IncompleteShortMarker})
	if err := first.AddExtension(ext); err != nil {
		t.Fatal(err)
	}
	down := &sink{}
	first.Link(down)
	first.SetPrev(&sink{})
	if err := first.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	_ = first.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = first.QueueFrame(frames.NewLLMContextFrame(llm.NewContext(llm.User("uh"))), frames.Downstream)
	down.waitFor(t, isEnd)
	_ = first.Stop()

	second := llmservice.New(&reply{text: CompleteMarker + " hi"})
	if err := second.AddExtension(ext); err != nil {
		t.Fatal(err)
	}
	up := &sink{}
	second.Link(&sink{})
	second.SetPrev(up)
	if err := second.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = second.Stop() })
	time.Sleep(100 * time.Millisecond)
	if n := reprompts(up); n != 0 {
		t.Fatalf("the first call's timer re-prompted the second call %d times", n)
	}
}
