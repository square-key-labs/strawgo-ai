package stt

import "github.com/square-key-labs/strawgo-ai/src/frames"

type TranscriptionType string

const (
	TranscriptionFinal   TranscriptionType = "transcription"
	TranscriptionInterim TranscriptionType = "interim_transcription"
	TranscriptionAny     TranscriptionType = "*"
)

type TextTransform func(text string, kind TranscriptionType) string

type textTransform struct {
	kind TranscriptionType
	fn   TextTransform
}

func (b *Base) AddTextTransformer(fn TextTransform, kind TranscriptionType) (remove func()) {
	entry := &textTransform{kind: kind, fn: fn}
	b.transformsMu.Lock()
	b.transforms = append(append([]*textTransform(nil), b.transforms...), entry)
	b.transformsMu.Unlock()
	return func() {
		b.transformsMu.Lock()
		defer b.transformsMu.Unlock()
		kept := make([]*textTransform, 0, len(b.transforms))
		for _, t := range b.transforms {
			if t != entry {
				kept = append(kept, t)
			}
		}
		b.transforms = kept
	}
}

func (b *Base) transformText(text string, kind TranscriptionType) string {
	b.transformsMu.RLock()
	ts := b.transforms
	b.transformsMu.RUnlock()
	for _, t := range ts {
		if t.kind == kind || t.kind == TranscriptionAny {
			text = t.fn(text, kind)
		}
	}
	return text
}

func (b *Base) transformFrame(frame frames.Frame) {
	switch f := frame.(type) {
	case *frames.TranscriptionFrame:
		f.Text = b.transformText(f.Text, TranscriptionFinal)
	case *frames.EagerTranscriptionFrame:
		if text := b.transformText(f.Text, TranscriptionFinal); text != f.Text {
			f.Text, f.Result = text, nil
		}
	case *frames.InterimTranscriptionFrame:
		if text := b.transformText(f.Text, TranscriptionInterim); text != f.Text {
			f.Text, f.Result = text, nil
		}
	}
}
