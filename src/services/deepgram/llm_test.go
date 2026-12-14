package deepgram

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/square-key-labs/strawgo-ai/src/llm"
)

type thinkRequest struct {
	path, auth string
	body       map[string]any
}

func thinkServer(t *testing.T, lines ...string) (*httptest.Server, chan thinkRequest) {
	t.Helper()
	reqs := make(chan thinkRequest, 4)
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		reqs <- thinkRequest{path: r.URL.Path, auth: r.Header.Get("Authorization"), body: body}
		w.Header().Set("Content-Type", "text/event-stream")
		for _, l := range lines {
			fmt.Fprint(w, l)
		}
	}))
	t.Cleanup(s.Close)
	return s, reqs
}

func TestDeepgramLLMDefaults(t *testing.T) {
	svc := NewLLMService(LLMConfig{})
	if got := svc.Settings().Model; got != "think-fast" {
		t.Fatalf("model = %q", got)
	}
}

func TestDeepgramLLMRequestShape(t *testing.T) {
	srv, reqs := thinkServer(t,
		"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"weather\",\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}]}}]}\n\n",
		"data: [DONE]\n\n")
	optOut := true
	cfg := LLMConfig{MIPOptOut: &optOut, ReasoningEffort: "none"}
	cfg.APIKey, cfg.BaseURL = "dg-key", srv.URL+"/v1"
	p := NewLLMProvider(cfg)
	_, settings := resolveLLM(cfg)
	temp, topP, maxTokens, seed := 0.2, 0.9, 50, 7
	settings.Temperature, settings.TopP, settings.MaxTokens, settings.Seed = &temp, &topP, &maxTokens, &seed
	snap := llm.Snapshot{
		Messages:   []llm.Message{llm.Developer("be brief"), llm.User("weather in Oslo?")},
		Tools:      llm.Tools{Functions: []llm.FunctionSchema{{Name: "weather", Description: "forecast", Properties: map[string]any{"city": map[string]any{"type": "string"}}}}},
		ToolChoice: llm.ToolChoice{Mode: llm.ToolChoiceRequired},
	}
	var calls []llm.ToolCall
	err := p.Stream(context.Background(), snap, settings, func(ev llm.Event) {
		if c, ok := ev.(llm.ToolCall); ok {
			calls = append(calls, c)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) != 1 || calls[0].Name != "weather" || string(calls[0].Arguments) != `{"city":"Oslo"}` {
		t.Fatalf("calls = %+v", calls)
	}
	req := <-reqs
	if req.path != "/v1/think" || req.auth != "Token dg-key" {
		t.Fatalf("path=%q auth=%q", req.path, req.auth)
	}
	b := req.body
	if b["model"] != "think-fast" || b["temperature"] != 0.2 || b["reasoning_effort"] != "none" || b["mip_opt_out"] != true {
		t.Fatalf("body = %v", b)
	}
	for _, field := range []string{"top_p", "seed", "max_tokens", "max_completion_tokens", "tool_choice"} {
		if _, ok := b[field]; ok {
			t.Fatalf("%s must not be sent: %v", field, b)
		}
	}
	if tools, _ := b["tools"].([]any); len(tools) != 1 {
		t.Fatalf("tools = %v", b["tools"])
	}
	msgs, _ := b["messages"].([]any)
	if len(msgs) != 2 || msgs[0].(map[string]any)["role"] == "developer" {
		t.Fatalf("messages = %v", msgs)
	}
}

func TestDeepgramLLMLeavesMIPAndReasoningUnsetByDefault(t *testing.T) {
	srv, reqs := thinkServer(t, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n", "data: [DONE]\n\n")
	cfg := LLMConfig{}
	cfg.BaseURL = srv.URL
	_, settings := resolveLLM(cfg)
	if err := NewLLMProvider(cfg).Stream(context.Background(), llm.Snapshot{Messages: []llm.Message{llm.User("hi")}}, settings, func(llm.Event) {}); err != nil {
		t.Fatal(err)
	}
	b := (<-reqs).body
	for _, field := range []string{"mip_opt_out", "reasoning_effort"} {
		if _, ok := b[field]; ok {
			t.Fatalf("%s must not be sent unless configured: %v", field, b)
		}
	}
}

func TestDeepgramLLMSendsTextPartsAsPlainText(t *testing.T) {
	srv, reqs := thinkServer(t, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n", "data: [DONE]\n\n")
	cfg := LLMConfig{}
	cfg.BaseURL = srv.URL
	_, settings := resolveLLM(cfg)
	msg := llm.Message{Role: llm.RoleUser, Parts: []llm.Part{llm.TextPart{Text: "Book a table. "}, llm.TextPart{Text: "For two."}}}
	if err := NewLLMProvider(cfg).Stream(context.Background(), llm.Snapshot{Messages: []llm.Message{msg}}, settings, func(llm.Event) {}); err != nil {
		t.Fatal(err)
	}
	msgs, _ := (<-reqs).body["messages"].([]any)
	if len(msgs) != 1 || msgs[0].(map[string]any)["content"] != "Book a table. For two." {
		t.Fatalf("messages = %v", msgs)
	}
}

func TestDeepgramLLMProviderSendsConfiguredReasoningEffort(t *testing.T) {
	srv, reqs := thinkServer(t, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n", "data: [DONE]\n\n")
	cfg := LLMConfig{ReasoningEffort: "none"}
	cfg.BaseURL = srv.URL
	p := NewLLMProvider(cfg)
	snap := llm.Snapshot{Messages: []llm.Message{llm.User("hi")}}
	for _, tc := range []struct {
		extra map[string]any
		want  string
	}{
		{nil, "none"},
		{map[string]any{"reasoning_effort": "high"}, "high"},
	} {
		if err := p.Stream(context.Background(), snap, llm.Settings{Model: DefaultLLMModel, Extra: tc.extra}, func(llm.Event) {}); err != nil {
			t.Fatal(err)
		}
		if got := (<-reqs).body["reasoning_effort"]; got != tc.want {
			t.Fatalf("reasoning_effort = %v, want %v", got, tc.want)
		}
	}
}
