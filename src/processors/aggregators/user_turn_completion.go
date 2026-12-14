package aggregators

import (
	"context"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	completion "github.com/square-key-labs/strawgo-ai/src/turns/user_stop/llm_turn_completion"
)

const (
	TurnCompleteMarker             = completion.CompleteMarker
	TurnIncompleteShortMarker      = completion.IncompleteShortMarker
	TurnIncompleteLongMarker       = completion.IncompleteLongMarker
	UserTurnCompletionInstructions = completion.Instructions
)

type UserTurnCompletionConfig = completion.Config

func DefaultUserTurnCompletionConfig() UserTurnCompletionConfig {
	return completion.DefaultConfig()
}

func WrapSystemPromptWithTurnCompletion(systemPrompt string, cfg UserTurnCompletionConfig) string {
	if systemPrompt == "" {
		return cfg.SystemInstruction()
	}
	return systemPrompt + "\n\n" + cfg.SystemInstruction()
}

type UserTurnCompletionProcessor struct {
	*processors.BaseProcessor

	ext *completion.Extension
}

func NewUserTurnCompletionProcessor(_ *llm.Context, cfg UserTurnCompletionConfig) *UserTurnCompletionProcessor {
	p := &UserTurnCompletionProcessor{ext: completion.New(cfg)}
	p.BaseProcessor = processors.NewBaseProcessor("UserTurnCompletionProcessor", p)
	p.ext.Attach(processorHost{p})
	return p
}

func (p *UserTurnCompletionProcessor) HandleFrame(_ context.Context, frame frames.Frame, direction frames.FrameDirection) error {
	p.ext.ProcessFrame(frame, direction)
	for _, f := range p.ext.FilterPushFrame(frame, direction) {
		if err := p.PushFrame(f, direction); err != nil {
			return err
		}
	}
	return nil
}

func (p *UserTurnCompletionProcessor) Stop() error {
	p.ext.Stop()
	return p.BaseProcessor.Stop()
}

type processorHost struct {
	p *UserTurnCompletionProcessor
}

func (h processorHost) Push(frame frames.Frame, direction frames.FrameDirection) {
	_ = h.p.PushFrame(frame, direction)
}

func (h processorHost) RunCalls(*llm.Context, []llm.ToolCall) {}

func (h processorHost) Queue(frame frames.Frame, direction frames.FrameDirection) {
	_ = h.p.QueueFrame(frame, direction)
}

func (h processorHost) CancelInference(*llm.Context) bool { return false }
