package sarvam

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/square-key-labs/strawgo-ai/src/llm"
)

type llmRequest struct {
	path    string
	headers http.Header
	body    map[string]any
}

func llmServer(t *testing.T) (*httptest.Server, chan llmRequest) {
	t.Helper()
	reqs := make(chan llmRequest, 1)
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		reqs <- llmRequest{path: r.URL.Path, headers: r.Header.Clone(), body: body}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	t.Cleanup(s.Close)
	return s, reqs
}

func sendOnce(t *testing.T, cfg LLMConfig, extra map[string]any) llmRequest {
	t.Helper()
	srv, reqs := llmServer(t)
	cfg.BaseURL = srv.URL + "/v2"
	if cfg.Model == "sarvam-105b-conversations" {
		cfg.BaseURL = srv.URL + "/v1"
	}
	svc := NewLLMService(cfg)
	settings := svc.Settings()
	settings.Extra = extra
	if err := NewLLMProvider(cfg).Stream(context.Background(), llm.Snapshot{Messages: []llm.Message{llm.User("hi")}}, settings, func(llm.Event) {}); err != nil {
		t.Fatal(err)
	}
	return <-reqs
}

func TestSarvamLLMDefaults(t *testing.T) {
	svc := NewLLMService(LLMConfig{})
	if svc.Settings().Model != "sarvam-105b" {
		t.Fatalf("model = %q", svc.Settings().Model)
	}
	for model, want := range map[string]string{
		"":                          "https://api.sarvam.ai/v2",
		"sarvam-105b":               "https://api.sarvam.ai/v2",
		"glm5.3-flash":              "https://api.sarvam.ai/v2",
		"sarvam-105b-conversations": "https://api.sarvam.ai/v1",
	} {
		if got := llmBaseURL(LLMConfig{Model: model}); got != want {
			t.Fatalf("base URL for %q = %q, want %q", model, got, want)
		}
	}
	if got := llmBaseURL(LLMConfig{Model: "sarvam-105b", BaseURL: "https://proxy/v2"}); got != "https://proxy/v2" {
		t.Fatalf("explicit base URL = %q", got)
	}
}

func TestSarvamLLMRequestShape(t *testing.T) {
	maxTokens := 64
	req := sendOnce(t, LLMConfig{APIKey: "sk", Settings: llm.Settings{MaxTokens: &maxTokens}}, nil)
	if req.body["max_tokens"] != float64(64) {
		t.Fatalf("max_tokens = %v", req.body["max_tokens"])
	}
	if req.path != "/v2/chat/completions" || req.headers.Get("Authorization") != "Bearer sk" || req.headers.Get("api-subscription-key") != "sk" {
		t.Fatalf("path=%q headers=%v", req.path, req.headers)
	}
	if _, ok := req.body["stream_options"]; ok {
		t.Fatalf("stream_options must not be sent: %v", req.body)
	}
}

func TestSarvamLLMReasoningDefaults(t *testing.T) {
	for _, tc := range []struct {
		name  string
		cfg   LLMConfig
		extra map[string]any
		want  any
	}{
		{"gemma4 turns reasoning off", LLMConfig{Model: "gemma4"}, nil, "none"},
		{"deepseekv4.1-flash turns reasoning off", LLMConfig{Model: "deepseekv4.1-flash"}, nil, "none"},
		{"glm5.3 gets its lowest", LLMConfig{Model: "glm5.3"}, nil, "low"},
		{"glm5.3-flash gets its lowest", LLMConfig{Model: "glm5.3-flash"}, nil, "low"},
		{"deepseekv4.1-flash-1017 turns reasoning off", LLMConfig{Model: "deepseekv4.1-flash-1017"}, nil, "none"},
		{"deepseekv4.1-flash-1017-interactive turns reasoning off", LLMConfig{Model: "deepseekv4.1-flash-1017-interactive"}, nil, "none"},
		{"qwen38-27b turns reasoning off", LLMConfig{Model: "qwen38-27b"}, nil, "none"},
		{"sarvam-105b keeps the vendor default", LLMConfig{Model: "sarvam-105b"}, nil, nil},
		{"explicit effort wins", LLMConfig{Model: "glm5.3"}, map[string]any{"reasoning_effort": "max"}, "max"},
		{"explicit none on sarvam-105b", LLMConfig{Model: "sarvam-105b"}, map[string]any{"reasoning_effort": "none"}, "none"},
		{"provider default kept", LLMConfig{Model: "gemma4", UseProviderThinkingDefault: true}, nil, nil},
		{"no default on v1", LLMConfig{Model: "sarvam-105b-conversations"}, nil, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := sendOnce(t, tc.cfg, tc.extra)
			if got := req.body["reasoning_effort"]; got != tc.want {
				t.Fatalf("reasoning_effort = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestSarvamLLMV1ModelFromSettings(t *testing.T) {
	cfg := LLMConfig{APIKey: "k", Settings: llm.Settings{Model: "sarvam-105b-conversations"}}
	pcfg, settings, _ := resolveLLM(cfg)
	if pcfg.BaseURL != "https://api.sarvam.ai/v1" || settings.Model != "sarvam-105b-conversations" {
		t.Fatalf("base URL %q for model %q", pcfg.BaseURL, settings.Model)
	}
}
