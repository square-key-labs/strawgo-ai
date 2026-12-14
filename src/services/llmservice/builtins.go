package llmservice

import (
	"slices"
	"strings"
	"sync"

	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
)

type builtins struct {
	mu           sync.RWMutex
	tools        []llm.FunctionSchema
	instructions []string
	observers    []func(llm.Snapshot)
}

func (b *builtins) Order() int { return 0 }

func (b *builtins) SystemInstruction() string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return joinInstructions(b.instructions...)
}

func (b *builtins) BuiltinTools(map[string]llm.FunctionOptions) []BuiltinTool {
	b.mu.RLock()
	defer b.mu.RUnlock()
	out := make([]BuiltinTool, len(b.tools))
	for i, schema := range b.tools {
		out[i] = BuiltinTool{Schema: schema}
	}
	return out
}

func (b *builtins) ObserveRequest(snapshot llm.Snapshot) {
	b.mu.RLock()
	observers := b.observers
	b.mu.RUnlock()
	for _, observe := range observers {
		observe(snapshot)
	}
}

func (s *Service) builtinsExtension() *builtins {
	s.builtinsOnce.Do(func() {
		s.builtins = &builtins{}
		s.attach(s.builtins)
	})
	return s.builtins
}

func (s *Service) AddRequestObserver(fn func(llm.Snapshot)) {
	if fn == nil {
		return
	}
	b := s.builtinsExtension()
	b.mu.Lock()
	b.observers = append(slices.Clone(b.observers), fn)
	b.mu.Unlock()
}

func (s *Service) AddBuiltinTool(schema llm.FunctionSchema) {
	b := s.builtinsExtension()
	b.mu.Lock()
	b.tools = slices.DeleteFunc(slices.Clone(b.tools), func(f llm.FunctionSchema) bool { return f.Name == schema.Name })
	b.tools = append(b.tools, schema)
	b.mu.Unlock()
}

func (s *Service) BuiltinTools() []llm.FunctionSchema {
	b := s.builtinsExtension()
	b.mu.RLock()
	defer b.mu.RUnlock()
	return slices.Clone(b.tools)
}

func (s *Service) AppendSystemInstruction(text string) {
	if strings.TrimSpace(text) == "" {
		return
	}
	b := s.builtinsExtension()
	b.mu.Lock()
	b.instructions = append(slices.Clone(b.instructions), text)
	b.mu.Unlock()
}

func (s *Service) LookupFunction(name string) (llm.FunctionHandler, llm.FunctionOptions, bool) {
	reg, ok := s.lookup(name)
	return reg.handler, reg.options, ok
}

func (s *Service) withBuiltins(snapshot llm.Snapshot, settings llm.Settings) (llm.Snapshot, llm.Settings) {
	tools := s.syncTools()
	if instructions := s.instructions(); len(instructions) > 0 {
		settings.SystemInstruction = joinInstructions(append([]string{settings.SystemInstruction}, instructions...)...)
	}
	if len(tools) > 0 {
		snapshot.Tools.Functions = s.withTools(snapshot.Tools.Functions, tools)
	}
	s.observe(snapshot)
	return snapshot, settings
}

func (s *Service) withTools(current []llm.FunctionSchema, builtin []BuiltinTool) []llm.FunctionSchema {
	functions := slices.Clone(current)
	for _, tool := range builtin {
		if slices.ContainsFunc(current, func(f llm.FunctionSchema) bool { return f.Name == tool.Schema.Name }) {
			if tool.Handler != nil {
				logger.Warn("[%s] %s is already a tool of its own; the model cannot use the built-in one", s.Name(), tool.Schema.Name)
			}
			continue
		}
		functions = append(functions, tool.Schema)
	}
	return functions
}

func joinInstructions(parts ...string) string {
	var kept []string
	for _, p := range parts {
		if p = strings.TrimSpace(p); p != "" {
			kept = append(kept, p)
		}
	}
	return strings.Join(kept, "\n\n")
}
