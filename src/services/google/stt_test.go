package google

import (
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
}
