package vertex

import (
	"fmt"
	"strings"
	"testing"

	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/services/gemini"
)

func TestNewLLMService_MissingProjectID(t *testing.T) {
	_, err := NewLLMService(LLMConfig{Location: "us-central1"})
	if err == nil || !strings.Contains(err.Error(), "ProjectID") {
		t.Fatalf("expected ProjectID error, got %v", err)
	}
}

func TestNewLLMService_MissingLocation(t *testing.T) {
	_, err := NewLLMService(LLMConfig{ProjectID: "test-project"})
	if err == nil || !strings.Contains(err.Error(), "Location") {
		t.Fatalf("expected Location error, got %v", err)
	}
}

func TestNewLLMService_InvalidCredentialsJSON(t *testing.T) {
	_, err := NewLLMService(LLMConfig{ProjectID: "p", Location: "us-central1", CredentialsJSON: []byte("not-json")})
	if err == nil || !strings.Contains(err.Error(), "credentials") {
		t.Fatalf("expected credentials error, got %v", err)
	}
}

func TestNewLLMService_Defaults(t *testing.T) {
	creds := []byte(`{"type":"authorized_user","client_id":"id","client_secret":"secret","refresh_token":"token"}`)
	svc, err := NewLLMService(LLMConfig{ProjectID: "p", Location: "asia-south1", SystemPrompt: "sys", CredentialsJSON: creds})
	if err != nil {
		t.Fatal(err)
	}
	s := svc.Settings()
	if s.Model != DefaultModel || s.SystemInstruction != "sys" {
		t.Errorf("settings = %+v", s)
	}
	if svc.Name() != processorName {
		t.Errorf("name = %q", svc.Name())
	}
}

func TestEndpoint(t *testing.T) {
	if got := Endpoint("asia-south1"); got != "https://asia-south1-aiplatform.googleapis.com" {
		t.Errorf("regional endpoint = %q", got)
	}
	if got := Endpoint("global"); got != "https://aiplatform.googleapis.com" {
		t.Errorf("global endpoint = %q", got)
	}
}

func TestDefaultModel_Constant(t *testing.T) {
	if !strings.HasPrefix(DefaultModel, "gemini-") {
		t.Errorf("DefaultModel = %q, expected gemini-* prefix", DefaultModel)
	}
}

func TestThinkingDefaults(t *testing.T) {
	creds := []byte(`{"type":"authorized_user","client_id":"id","client_secret":"secret","refresh_token":"token"}`)
	snap := llm.Snapshot{Messages: []llm.Message{llm.User("hi")}}
	for _, tc := range []struct {
		name string
		cfg  LLMConfig
		want any
	}{
		{"lowest level", LLMConfig{}, map[string]any{"thinkingLevel": "low"}},
		{"explicit setting wins", LLMConfig{Thinking: &gemini.Thinking{Level: "high"}}, map[string]any{"thinkingLevel": "high"}},
		{"provider default kept", LLMConfig{UseProviderThinkingDefault: true}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := tc.cfg
			cfg.ProjectID, cfg.Location, cfg.CredentialsJSON = "p", "global", creds
			p, err := NewProvider(cfg)
			if err != nil {
				t.Fatal(err)
			}
			gen, _ := p.BuildRequest(snap, llm.Settings{Model: "gemini-4-neon"})["generationConfig"].(map[string]any)
			if fmt.Sprint(gen["thinkingConfig"]) != fmt.Sprint(tc.want) {
				t.Fatalf("thinkingConfig = %v, want %v", gen["thinkingConfig"], tc.want)
			}
		})
	}
}
