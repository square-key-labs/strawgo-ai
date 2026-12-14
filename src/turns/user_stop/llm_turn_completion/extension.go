package llm_turn_completion

import (
	"strings"
	"sync"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/services/llmservice"
)

const (
	CompleteMarker        = "✓"
	IncompleteShortMarker = "○"
	IncompleteLongMarker  = "◐"
)

const (
	defaultShortTimeout = 5 * time.Second
	defaultLongTimeout  = 10 * time.Second

	defaultShortPrompt = `The user paused briefly. Generate a brief, natural prompt to encourage them to continue.

IMPORTANT: You MUST respond with ✓ followed by your message. Do NOT output ○ or ◐ - the user has already been given time to continue.

Your response should:
- Be contextually relevant to what was just discussed
- Sound natural and conversational
- Be very concise (1 sentence max)
- Gently prompt them to continue

Example format: ✓ Go ahead, I'm listening.

Generate your ✓ response now.`

	defaultLongPrompt = `The user has been quiet for a while. Generate a friendly check-in message.

IMPORTANT: You MUST respond with ✓ followed by your message. Do NOT output ○ or ◐ - the user has already been given plenty of time.

Your response should:
- Acknowledge they might be thinking or busy
- Offer to help or continue when ready
- Be warm and understanding
- Be brief (1 sentence)

Example format: ✓ No rush! Let me know when you're ready to continue.

Generate your ✓ response now.`

	Instructions = `
CRITICAL INSTRUCTION - MANDATORY RESPONSE FORMAT:
Every single response MUST begin with a turn completion indicator. This is not optional.

TURN COMPLETION DECISION FRAMEWORK:
Ask yourself: "Has the user provided enough information for me to give a meaningful, substantive response?"

Mark as COMPLETE (✓) when:
- The user has answered your question with actual content
- The user has made a complete request or statement
- The user has provided all necessary information for you to respond meaningfully
- The conversation can naturally progress to your substantive response

Mark as INCOMPLETE SHORT (○) when the user will likely continue soon:
- The user was clearly cut off mid-sentence or mid-word
- The user is in the middle of a thought that got interrupted
- Brief technical interruption (they'll resume in a few seconds)

Mark as INCOMPLETE LONG (◐) when the user needs more time:
- The user explicitly asks for time: "let me think", "give me a minute", "hold on"
- The user is clearly pondering or deliberating: "hmm", "well...", "that's a good question"
- The user acknowledged but hasn't answered yet: "That's interesting..."
- The response feels like a preamble before the actual answer

RESPOND in one of these three formats:
1. If COMPLETE: ` + "`✓`" + ` followed by a space and your full substantive response
2. If INCOMPLETE SHORT: ONLY the character ` + "`○`" + ` (user will continue in a few seconds)
3. If INCOMPLETE LONG: ONLY the character ` + "`◐`" + ` (user needs more time to think)

KEY INSIGHT: Grammatically complete ≠ conversationally complete.
"Yes." is complete. "I'd like to..." is NOT complete.

Never skip the marker. Never explain it. The marker MUST be the first character of your response.`
)

type Config struct {
	Instructions string

	IncompleteShortTimeout time.Duration

	IncompleteLongTimeout time.Duration

	IncompleteShortPrompt string

	IncompleteLongPrompt string
}

func DefaultConfig() Config {
	return Config{
		IncompleteShortTimeout: defaultShortTimeout,
		IncompleteLongTimeout:  defaultLongTimeout,
	}
}

func (c Config) SystemInstruction() string {
	if c.Instructions == "" {
		return Instructions
	}
	return c.Instructions
}

type Extension struct {
	cfg Config
	log *logger.Logger

	mu         sync.Mutex
	host       llmservice.Host
	buffer     string
	suppressed bool
	complete   bool
	timer      *time.Timer
	timerGen   uint64
}

func New(cfg Config) *Extension {
	if cfg.IncompleteShortTimeout == 0 {
		cfg.IncompleteShortTimeout = defaultShortTimeout
	}
	if cfg.IncompleteLongTimeout == 0 {
		cfg.IncompleteLongTimeout = defaultLongTimeout
	}
	if cfg.IncompleteShortPrompt == "" {
		cfg.IncompleteShortPrompt = defaultShortPrompt
	}
	if cfg.IncompleteLongPrompt == "" {
		cfg.IncompleteLongPrompt = defaultLongPrompt
	}
	return &Extension{cfg: cfg, log: logger.WithPrefix("UserTurnCompletion")}
}

func (e *Extension) Order() int { return -1 }

func (e *Extension) SystemInstruction() string { return e.cfg.SystemInstruction() }

func (e *Extension) Attach(host llmservice.Host) {
	e.mu.Lock()
	e.host = host
	e.mu.Unlock()
}

func (e *Extension) ProcessFrame(frame frames.Frame, _ frames.FrameDirection) {
	switch frame.(type) {
	case *frames.InterruptionFrame:
		e.mu.Lock()
		defer e.mu.Unlock()
		e.cancelTimerLocked()
		e.resetLocked()
	case *frames.EndFrame, *frames.CancelFrame, *frames.UserStartedSpeakingFrame:
		e.Stop()
	}
}

func (e *Extension) Stop() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.cancelTimerLocked()
}

func (e *Extension) FilterPushFrame(frame frames.Frame, direction frames.FrameDirection) []frames.Frame {
	e.mu.Lock()
	defer e.mu.Unlock()
	switch f := frame.(type) {
	case *frames.LLMFullResponseEndFrame:
		hadBuffer := e.buffer != ""
		markerFound := e.complete || e.suppressed
		buffer := e.buffer
		if !e.suppressed {
			e.cancelTimerLocked()
		}
		e.resetLocked()
		if !markerFound && hadBuffer {
			e.log.Warn("filter_incomplete_user_turns: LLM response had no turn completion marker (✓/○/◐) — pushing buffered text anyway. Is the system prompt missing turn completion instructions?")
			return []frames.Frame{frames.NewLLMTextFrame(buffer), frame}
		}
	case *frames.LLMTextFrame:
		if direction == frames.Downstream {
			return e.tokenLocked(f.Text)
		}
	case *frames.TextFrame:
		if direction == frames.Downstream {
			return e.tokenLocked(f.Text)
		}
	}
	return []frames.Frame{frame}
}

func (e *Extension) tokenLocked(text string) []frames.Frame {
	if e.complete {
		return []frames.Frame{frames.NewLLMTextFrame(text)}
	}
	if e.suppressed {
		return []frames.Frame{skipTTS(text)}
	}
	e.buffer += text
	for _, m := range []struct {
		marker  string
		timeout time.Duration
		prompt  string
	}{
		{IncompleteShortMarker, e.cfg.IncompleteShortTimeout, e.cfg.IncompleteShortPrompt},
		{IncompleteLongMarker, e.cfg.IncompleteLongTimeout, e.cfg.IncompleteLongPrompt},
	} {
		if strings.Contains(e.buffer, m.marker) {
			f := skipTTS(e.buffer)
			e.buffer = ""
			e.suppressed = true
			e.startTimerLocked(m.timeout, m.prompt)
			return []frames.Frame{f}
		}
	}
	idx := strings.Index(e.buffer, CompleteMarker)
	if idx < 0 {
		return nil
	}
	end := idx + len(CompleteMarker)
	out := []frames.Frame{skipTTS(e.buffer[:end])}
	remainder := strings.TrimLeft(e.buffer[end:], " ")
	e.complete = true
	e.buffer = ""
	if remainder != "" {
		out = append(out, frames.NewLLMTextFrame(remainder))
	}
	return out
}

func skipTTS(text string) *frames.LLMTextFrame {
	f := frames.NewLLMTextFrame(text)
	f.SkipTTS = true
	return f
}

func (e *Extension) startTimerLocked(timeout time.Duration, prompt string) {
	e.cancelTimerLocked()
	gen := e.timerGen
	e.timer = time.AfterFunc(timeout, func() {
		e.mu.Lock()
		if gen != e.timerGen {
			e.mu.Unlock()
			return
		}
		e.timer = nil
		host := e.host
		e.mu.Unlock()
		if host == nil {
			return
		}
		e.log.Info("Incomplete turn timeout fired (%v), re-prompting LLM", timeout)
		host.Push(frames.NewLLMMessagesAppendFrame([]llm.Message{llm.System(prompt)}, true), frames.Upstream)
	})
	e.log.Debug("Turn completion timer started (%v)", timeout)
}

func (e *Extension) cancelTimerLocked() {
	e.timerGen++
	if e.timer != nil {
		e.timer.Stop()
		e.timer = nil
		e.log.Debug("Turn completion timer cancelled")
	}
}

func (e *Extension) resetLocked() {
	e.buffer = ""
	e.suppressed = false
	e.complete = false
}
