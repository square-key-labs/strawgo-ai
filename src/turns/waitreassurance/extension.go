package waitreassurance

import (
	"math"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/services/llmservice"
)

const (
	SilentMark      = "∅"
	DefaultInterval = 10 * time.Second
	markerKind      = "silent"

	Instruction = "While background work you started on the user's behalf is in flight and the conversation has " +
		`gone quiet, a developer message beginning "The user is waiting on background work you started ` +
		`on their behalf" will say so. That message asks one thing: to reassure the user, if needed, ` +
		"that the work is still underway. Answer that message with exactly {mark} to " +
		"respond with silence (after any marker your instructions require). Otherwise, say one short " +
		"sentence, in your own voice and with wording that varies from previous reassurances about the " +
		"same work, that makes clear the work has been going on since the user asked and is " +
		`continuing: a "still", not a start. Keep it general, naming at most the kind of step under ` +
		"way, unless the user asked for detail: then name the step, drawing on the notes the work has " +
		"produced. Never report a result or a finding, never say the work is done, and ask no " +
		"questions and make no offers or promises, not even to keep the user posted. {mark} is only " +
		"ever the answer to that message. Whatever the user says, answer them, and when the work " +
		"reports back, tell the user, however often you have chosen silence before."

	Prompt = "The user is waiting on background work you started on their behalf, and nothing has been said " +
		"for about {quiet_secs} seconds. Reassure them, if needed, that the work is still underway. " +
		"When deciding what to say (or in some cases, whether to say anything at all), consider the " +
		"user's preferences (for example, they may have asked for only the final result of the work " +
		"and no progress updates along the way) as well as what would now sound natural and " +
		"reassuring in the conversation."
)

type Config struct {
	Interval    time.Duration
	Instruction string
	Prompt      string
	SilentMark  string
}

type Extension struct {
	cfg Config

	mu      sync.Mutex
	host    llmservice.Host
	opening string
	decided bool
	silent  bool
}

func New(cfg Config) *Extension {
	if cfg.Interval <= 0 {
		cfg.Interval = DefaultInterval
	}
	if cfg.Instruction == "" {
		cfg.Instruction = Instruction
	}
	if cfg.Prompt == "" {
		cfg.Prompt = Prompt
	}
	if cfg.SilentMark == "" {
		cfg.SilentMark = SilentMark
	}
	return &Extension{cfg: cfg}
}

func (e *Extension) Order() int { return 0 }

func (e *Extension) SystemInstruction() string {
	return strings.ReplaceAll(e.cfg.Instruction, "{mark}", e.cfg.SilentMark)
}

func (e *Extension) Attach(host llmservice.Host) {
	e.mu.Lock()
	e.host = host
	e.mu.Unlock()
}

func (e *Extension) ProcessFrame(frame frames.Frame, _ frames.FrameDirection) {
	switch f := frame.(type) {
	case *frames.StartFrame:
		e.push(frames.NewUserWaitingTimeoutUpdateFrame(e.cfg.Interval), frames.Upstream)
	case *frames.UserWaitingFrame:
		quiet := strconv.Itoa(int(math.Round(f.QuietFor.Seconds())))
		logger.Debug("[waitreassurance] asking the model whether to reassure the user (%ss quiet)", quiet)
		prompt := strings.NewReplacer("{quiet_secs}", quiet, "{mark}", e.cfg.SilentMark).Replace(e.cfg.Prompt)
		e.push(frames.NewLLMMessagesAppendFrame([]llm.Message{llm.Developer(prompt)}, true), frames.Downstream)
	case *frames.InterruptionFrame:
		e.mu.Lock()
		e.resetLocked()
		e.mu.Unlock()
	}
}

func (e *Extension) FilterPushFrame(frame frames.Frame, direction frames.FrameDirection) []frames.Frame {
	e.mu.Lock()
	defer e.mu.Unlock()
	switch f := frame.(type) {
	case *frames.LLMFullResponseStartFrame:
		e.resetLocked()
	case *frames.LLMFullResponseEndFrame:
		if !e.decided && strings.TrimSpace(e.opening) != "" {
			e.decided = true
			return []frames.Frame{frames.NewLLMTextFrame(e.opening), frame}
		}
	case *frames.LLMTextFrame:
		if direction == frames.Downstream && !f.SkipTTS {
			return e.readLocked(f)
		}
	}
	return []frames.Frame{frame}
}

func (e *Extension) readLocked(f *frames.LLMTextFrame) []frames.Frame {
	if e.silent {
		return nil
	}
	if e.decided {
		return []frames.Frame{f}
	}
	held := e.opening != ""
	e.opening += f.Text
	text := strings.TrimLeftFunc(e.opening, unicode.IsSpace)
	mark := e.cfg.SilentMark
	switch {
	case text == "":
		return nil
	case strings.HasPrefix(text, mark):
		logger.Debug("[waitreassurance] the model chose to say nothing")
		e.decided, e.silent = true, true
		down := frames.NewLLMMarkerResponseFrame(e.opening, mark, markerKind, []string{mark})
		up := frames.NewLLMMarkerResponseFrame(e.opening, mark, markerKind, []string{mark})
		down.SetBroadcastSiblingID(strconv.FormatUint(up.ID(), 10))
		up.SetBroadcastSiblingID(strconv.FormatUint(down.ID(), 10))
		if host := e.host; host != nil {
			go host.Push(up, frames.Upstream)
		}
		return []frames.Frame{down}
	case strings.HasPrefix(mark, text):
		return nil
	}
	e.decided = true
	if held {
		return []frames.Frame{frames.NewLLMTextFrame(e.opening)}
	}
	return []frames.Frame{f}
}

func (e *Extension) push(frame frames.Frame, direction frames.FrameDirection) {
	e.mu.Lock()
	host := e.host
	e.mu.Unlock()
	if host != nil {
		host.Push(frame, direction)
	}
}

func (e *Extension) resetLocked() {
	e.opening = ""
	e.decided = false
	e.silent = false
}
