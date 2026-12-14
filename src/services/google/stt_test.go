package google

import (
	"encoding/json"
	"testing"

	"github.com/square-key-labs/strawgo-ai/src/frames"
)

func TestGoogleSTTLanguageUpdateReplacesConfiguredLanguages(t *testing.T) {
	s, err := NewSTTService(STTConfig{APIKey: "k", ProjectID: "p", Languages: []string{"en-US", "hi-IN"}})
	if err != nil {
		t.Fatal(err)
	}
	languages := func() []string {
		_, langs, err := s.request(nil)
		if err != nil {
			t.Fatal(err)
		}
		return langs
	}
	if got := languages(); len(got) != 2 || got[0] != "en-US" {
		t.Fatalf("initial languages = %v", got)
	}
	s.SetLanguage("es-ES")
	if got := languages(); len(got) != 1 || got[0] != "es-ES" {
		t.Fatalf("after language update = %v", got)
	}
	_ = s.UpdateSettings(frames.STTSettings{Extra: map[string]any{STTExtraLanguageCodes: []string{"fr-FR", "de-DE"}}})
	if got := languages(); len(got) != 2 || got[0] != "fr-FR" {
		t.Fatalf("after language_codes update = %v", got)
	}
	s.SetModel("chirp_2")
	if got := languages(); len(got) != 2 || got[0] != "fr-FR" {
		t.Fatalf("after model update = %v", got)
	}
	s.SetLanguage("es-ES")
	_ = s.UpdateSettings(frames.STTSettings{Extra: map[string]any{STTExtraLanguageCodes: []string{"fr-FR", "de-DE"}}})
	if got := languages(); len(got) != 2 || got[0] != "fr-FR" {
		t.Fatalf("after switching back to the earlier language list = %v", got)
	}
	s.SetLanguage("es-ES")
	if got := languages(); len(got) != 1 || got[0] != "es-ES" {
		t.Fatalf("after switching back to the earlier language = %v", got)
	}
}

func TestGoogleSTTEncoding(t *testing.T) {
	encodingOf := func(cfg STTConfig) any {
		s, err := NewSTTService(cfg)
		if err != nil {
			t.Fatal(err)
		}
		body, _, err := s.request(nil)
		if err != nil {
			t.Fatal(err)
		}
		var req struct {
			Config struct {
				ExplicitDecodingConfig map[string]any `json:"explicitDecodingConfig"`
			} `json:"config"`
		}
		if err := json.Unmarshal(body, &req); err != nil {
			t.Fatal(err)
		}
		return req.Config.ExplicitDecodingConfig["encoding"]
	}
	if got := encodingOf(STTConfig{APIKey: "k", ProjectID: "p"}); got != "LINEAR16" {
		t.Fatalf("default encoding = %v", got)
	}
	if got := encodingOf(STTConfig{APIKey: "k", ProjectID: "p", Encoding: "MULAW", SampleRate: 8000}); got != "MULAW" {
		t.Fatalf("mulaw encoding = %v", got)
	}
	if _, err := NewSTTService(STTConfig{APIKey: "k", ProjectID: "p", Encoding: "OPUS"}); err == nil {
		t.Fatal("unsupported encoding accepted")
	}
}
