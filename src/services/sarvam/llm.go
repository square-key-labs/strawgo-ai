package sarvam

import (
	"slices"
	"strings"

	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/services/llmservice"
	"github.com/square-key-labs/strawgo-ai/src/services/openaicompat"
)

const (
	DefaultLLMAPIURL = "https://api.sarvam.ai"
	DefaultLLMModel  = "sarvam-105b"
)

var LLMModels = []string{
	"deepseekv4.1-flash",
	"deepseekv4.1-flash-1017",
	"deepseekv4.1-flash-1017-interactive",
	"gemma4",
	"glm5.3",
	"glm5.3-flash",
	"qwen38-27b",
	"sarvam-105b",
	"sarvam-105b-conversations",
}

var v1Models = []string{"sarvam-105b-conversations"}

var reasoningDefaults = map[string]string{
	"deepseekv4.1-flash":                  "none",
	"deepseekv4.1-flash-1017":             "none",
	"deepseekv4.1-flash-1017-interactive": "none",
	"gemma4":                              "none",
	"glm5.3":                              "low",
	"glm5.3-flash":                        "low",
	"qwen38-27b":                          "none",
}

type LLMConfig = openaicompat.ServiceConfig

func llmBaseURL(cfg LLMConfig) string {
	if cfg.BaseURL != "" {
		return cfg.BaseURL
	}
	model := cfg.Model
	if model == "" {
		model = cfg.Settings.Model
	}
	if slices.Contains(v1Models, model) {
		return DefaultLLMAPIURL + "/v1"
	}
	return DefaultLLMAPIURL + "/v2"
}

func resolveLLM(cfg LLMConfig) (openaicompat.Config, llm.Settings, []openaicompat.Option) {
	cfg.BaseURL = llmBaseURL(cfg)
	if cfg.APIKey != "" {
		headers := make(map[string]string, len(cfg.Headers)+1)
		for k, v := range cfg.Headers {
			headers[k] = v
		}
		headers["api-subscription-key"] = cfg.APIKey
		cfg.Headers = headers
	}
	pcfg, settings := cfg.Resolve(openaicompat.Defaults{Name: "Sarvam", Model: DefaultLLMModel})
	if !slices.Contains(LLMModels, settings.Model) {
		logger.Warn("[Sarvam] %q is not a Sarvam chat model (%s)", settings.Model, strings.Join(LLMModels, ", "))
	}
	v1 := strings.HasSuffix(strings.TrimRight(pcfg.BaseURL, "/"), "/v1")
	keepVendorDefault := cfg.UseProviderThinkingDefault
	return pcfg, settings, []openaicompat.Option{
		openaicompat.WithoutDeveloperRole(),
		openaicompat.WithoutStreamOptions(),
		openaicompat.WithBodyHook(func(body map[string]any, s llm.Settings) {
			if v1 || keepVendorDefault || reasoningConfigured(s.Extra) {
				return
			}
			if effort, ok := reasoningDefaults[s.Model]; ok {
				body["reasoning_effort"] = effort
			}
		}),
	}
}

func reasoningConfigured(extra map[string]any) bool {
	if _, ok := extra["reasoning_effort"]; ok {
		return true
	}
	body, _ := extra["extra_body"].(map[string]any)
	_, ok := body["reasoning_effort"]
	return ok
}

func NewLLMProvider(cfg LLMConfig) *openaicompat.Provider {
	pcfg, _, opts := resolveLLM(cfg)
	return openaicompat.New(pcfg, opts...)
}

func NewLLMService(cfg LLMConfig) *llmservice.Service {
	pcfg, settings, opts := resolveLLM(cfg)
	return openaicompat.Wrap(openaicompat.New(pcfg, opts...), settings, cfg.ServiceOptions...)
}
