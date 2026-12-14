package transcript

import (
	"context"
	"sync"
	"testing"

	"github.com/square-key-labs/strawgo-ai/src/frames"
)

func assistantTranscript(t *testing.T, texts ...*frames.TTSTextFrame) string {
	t.Helper()
	a := NewAssistantProcessor()
	var mu sync.Mutex
	var got []string
	a.OnTranscriptUpdate(func(m Message) {
		mu.Lock()
		got = append(got, m.Content)
		mu.Unlock()
	})
	for _, f := range texts {
		if err := a.HandleFrame(context.Background(), f, frames.Downstream); err != nil {
			t.Fatal(err)
		}
	}
	if err := a.HandleFrame(context.Background(), frames.NewBotStoppedSpeakingFrame(), frames.Downstream); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(got) != 1 {
		t.Fatalf("transcripts = %q", got)
	}
	return got[0]
}

func TestAssistantTranscriptKeepsTokenSpacing(t *testing.T) {
	var fs []*frames.TTSTextFrame
	for _, text := range []string{"ส", "วั", "ส", "ดี", " คุ", "ณ"} {
		fs = append(fs, frames.NewTTSTextFrame(text, frames.TextTypeToken, "c1"))
	}
	if got := assistantTranscript(t, fs...); got != "สวัสดี คุณ" {
		t.Fatalf("transcript = %q", got)
	}
}

func TestAssistantTranscriptSpacesWords(t *testing.T) {
	got := assistantTranscript(t,
		frames.NewTTSTextFrame("Hello", frames.TextTypeWord, "c1"),
		frames.NewTTSTextFrame("world.", frames.TextTypeWord, "c1"),
	)
	if got != "Hello world." {
		t.Fatalf("transcript = %q", got)
	}
}
