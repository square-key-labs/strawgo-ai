package deepgram

import (
	"strings"
	"sync"

	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/services/llmservice"
	"github.com/square-key-labs/strawgo-ai/src/services/openaicompat"
)

const (
	DefaultLLMBaseURL = "https://api.deepgram.com/v1"
	DefaultLLMModel   = "think-fast"
)

type LLMConfig struct {
	openaicompat.ServiceConfig
	ReasoningEffort string
	MIPOptOut       *bool
}

var unsupportedThinkFields = []string{"top_p", "seed", "max_tokens", "tool_choice", "response_format"}

func llmOptions(cfg LLMConfig) []openaicompat.Option {
	var warned sync.Map
	return []openaicompat.Option{
		openaicompat.WithPath("/think"),
		openaicompat.WithAuthHeader("Authorization", "Token "),
		openaicompat.WithoutDeveloperRole(),
		openaicompat.WithMessageTransform(flattenTextParts),
		openaicompat.WithBodyHook(func(body map[string]any, _ llm.Settings) {
			for _, field := range unsupportedThinkFields {
				if _, ok := body[field]; !ok {
					continue
				}
				delete(body, field)
				if _, seen := warned.LoadOrStore(field, true); !seen {
					logger.Warn("[DeepgramLLM] Deepgram /v1/think does not support %s; ignoring", field)
				}
			}
			if cfg.ReasoningEffort != "" {
				body["reasoning_effort"] = cfg.ReasoningEffort
			}
			if cfg.MIPOptOut != nil {
				body["mip_opt_out"] = *cfg.MIPOptOut
			}
		}),
	}
}

func flattenTextParts(msgs []openaicompat.Message, _ llm.Settings) []openaicompat.Message {
	for i, m := range msgs {
		parts, ok := m.Content.([]openaicompat.ContentPart)
		if !ok {
			continue
		}
		var text strings.Builder
		for _, p := range parts {
			if p.Type != "text" {
				ok = false
				break
			}
			text.WriteString(p.Text)
		}
		if ok {
			msgs[i].Content = text.String()
		}
	}
	return msgs
}

func resolveLLM(cfg LLMConfig) (openaicompat.Config, llm.Settings) {
	d := openaicompat.Defaults{Name: "DeepgramLLM", BaseURL: DefaultLLMBaseURL, Model: DefaultLLMModel}
	if cfg.ReasoningEffort != "" {
		d.Settings.Extra = map[string]any{"reasoning_effort": cfg.ReasoningEffort}
	}
	return cfg.ServiceConfig.Resolve(d)
}

func NewLLMProvider(cfg LLMConfig) *openaicompat.Provider {
	pcfg, _ := resolveLLM(cfg)
	return openaicompat.New(pcfg, llmOptions(cfg)...)
}

func NewLLMService(cfg LLMConfig) *llmservice.Service {
	pcfg, settings := resolveLLM(cfg)
	return openaicompat.Wrap(openaicompat.New(pcfg, llmOptions(cfg)...), settings, cfg.ServiceOptions...)
}
