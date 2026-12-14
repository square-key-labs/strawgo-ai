package aggregators

import (
	"sync"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
)

const markerKindSilent = "silent"

type stopper interface {
	Stop() bool
}

type UserIdleController struct {
	onIdle    func()
	onWaiting func(quietFor time.Duration)

	after func(time.Duration, func()) stopper
	now   func() time.Time

	mu             sync.Mutex
	timeout        time.Duration
	waitingTimeout time.Duration
	onConnected    bool
	waiting        bool
	botSpeaking    bool
	userTurn       bool
	replyOwed      bool
	calls          map[string]struct{}
	work           map[string]struct{}
	quietSince     time.Time
	timer          stopper
	gen            uint64
	closed         bool
}

func NewUserIdleController(timeout time.Duration, onIdle func()) *UserIdleController {
	return &UserIdleController{
		timeout: timeout,
		onIdle:  onIdle,
		after:   func(d time.Duration, f func()) stopper { return time.AfterFunc(d, f) },
		now:     time.Now,
		calls:   make(map[string]struct{}),
		work:    make(map[string]struct{}),
	}
}

func (c *UserIdleController) SetUserWaiting(timeout time.Duration, onWaiting func(quietFor time.Duration)) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.waitingTimeout = timeout
	c.onWaiting = onWaiting
}

func (c *UserIdleController) SetIdleOnClientConnected(on bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.onConnected = on
}

func (c *UserIdleController) WaitingForUser() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.waiting
}

func (c *UserIdleController) FunctionCallsInProgress() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.calls) > 0
}

func (c *UserIdleController) BackgroundWorkInProgress() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.work) > 0
}

func (c *UserIdleController) Timeout() time.Duration {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.timeout
}

func (c *UserIdleController) WaitingTimeout() time.Duration {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.waitingTimeout
}

func (c *UserIdleController) ProcessFrame(frame frames.Frame) {
	c.mu.Lock()
	defer c.mu.Unlock()

	switch f := frame.(type) {
	case *frames.UserIdleTimeoutUpdateFrame:
		c.timeout = f.Timeout
		switch {
		case len(c.work) > 0:
		case c.timeout <= 0:
			c.cancelLocked()
		case c.waiting:
			c.startIdleLocked()
		}
	case *frames.UserWaitingTimeoutUpdateFrame:
		c.waitingTimeout = f.Timeout
		switch {
		case len(c.work) == 0:
		case c.waitingTimeout <= 0:
			c.cancelLocked()
		case c.quietLocked():
			c.startWaitingLocked()
		}
	case *frames.ClientConnectedFrame:
		if c.onConnected && c.quietLocked() {
			c.quietSince = c.now()
			c.startAfterBotTurnLocked()
		}
	case *frames.BotStoppedSpeakingFrame:
		c.botSpeaking = false
		if !c.userTurn {
			c.quietSince = c.now()
			c.startAfterBotTurnLocked()
		}
	case *frames.BotStartedSpeakingFrame:
		c.botSpeaking = true
		c.replyOwed = false
		c.waiting = false
		c.quietSince = time.Time{}
		c.cancelLocked()
	case *frames.UserStartedSpeakingFrame:
		c.replyOwed = false
		c.waiting = false
		c.userTurn = true
		c.quietSince = time.Time{}
		c.cancelLocked()
	case *frames.UserStoppedSpeakingFrame:
		c.userTurn = false
		if !c.botSpeaking {
			c.quietSince = c.now()
		}
	case *frames.LLMMarkerResponseFrame:
		if f.Kind == markerKindSilent {
			c.replyOwed = false
			if c.quietLocked() {
				c.startAfterBotTurnLocked()
			}
		}
	case *frames.FunctionCallsStartedFrame:
		c.waiting = false
		for _, call := range f.FunctionCalls {
			c.calls[call.ToolCallID] = struct{}{}
		}
		c.cancelLocked()
	case *frames.FunctionCallResultFrame:
		if f.Properties == nil || f.Properties.IsFinal {
			if _, ok := c.calls[f.ToolCallID]; ok && functionResultRunsLLM(f) && f.Delivery != llm.ResultDeliverySilent {
				c.replyOwed = true
			}
			c.settleCallLocked(f.ToolCallID)
		}
	case *frames.FunctionCallCancelFrame:
		c.settleCallLocked(f.ToolCallID)
	case *frames.BackgroundWorkStartedFrame:
		first := len(c.work) == 0
		c.work[f.WorkID] = struct{}{}
		if first && c.quietLocked() {
			c.startWaitingLocked()
		}
	case *frames.BackgroundWorkFinishedFrame:
		if _, ok := c.work[f.WorkID]; !ok {
			return
		}
		delete(c.work, f.WorkID)
		if len(c.work) == 0 && c.replyOwed {
			c.cancelLocked()
		} else if len(c.work) == 0 && c.quietLocked() {
			if len(c.calls) == 0 {
				c.waiting = true
			}
			c.startLocked()
		}
	}
}

func (c *UserIdleController) UserTurnStarted() {
	c.ProcessFrame(frames.NewUserStartedSpeakingFrame())
}

func (c *UserIdleController) UserTurnStopped() {
	c.ProcessFrame(frames.NewUserStoppedSpeakingFrame())
}

func (c *UserIdleController) WaitForUser() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.quietLocked() {
		c.startAfterBotTurnLocked()
	}
}

func (c *UserIdleController) Stop() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	c.cancelLocked()
}

func (c *UserIdleController) quietLocked() bool {
	return !c.botSpeaking && !c.userTurn
}

func (c *UserIdleController) startAfterBotTurnLocked() {
	if len(c.calls) == 0 {
		c.waiting = true
	}
	c.startLocked()
}

func (c *UserIdleController) settleCallLocked(id string) {
	if _, ok := c.calls[id]; !ok {
		return
	}
	delete(c.calls, id)
	if len(c.calls) == 0 && len(c.work) > 0 && c.quietLocked() {
		c.startWaitingLocked()
	}
}

func (c *UserIdleController) startLocked() {
	c.cancelLocked()
	if len(c.work) > 0 {
		c.startWaitingLocked()
	} else if len(c.calls) == 0 {
		c.startIdleLocked()
	}
}

func (c *UserIdleController) startIdleLocked() {
	c.cancelLocked()
	if c.timeout <= 0 || c.closed || c.onIdle == nil {
		return
	}
	onIdle := c.onIdle
	c.armLocked(c.timeout, func(time.Duration) { onIdle() })
}

func (c *UserIdleController) startWaitingLocked() {
	c.cancelLocked()
	if c.waitingTimeout <= 0 || c.closed || c.onWaiting == nil {
		return
	}
	c.armLocked(c.waitingTimeout, c.onWaiting)
}

func (c *UserIdleController) armLocked(d time.Duration, fire func(quietFor time.Duration)) {
	gen := c.gen
	c.timer = c.after(d, func() {
		c.mu.Lock()
		if gen != c.gen || c.closed {
			c.mu.Unlock()
			return
		}
		c.timer = nil
		var quiet time.Duration
		if !c.quietSince.IsZero() {
			quiet = c.now().Sub(c.quietSince)
		}
		c.mu.Unlock()
		fire(quiet)
	})
}

func (c *UserIdleController) cancelLocked() {
	c.gen++
	if c.timer != nil {
		c.timer.Stop()
		c.timer = nil
	}
}
