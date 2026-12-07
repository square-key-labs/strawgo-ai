package processors

import (
	"context"
	"sync"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/logger"
)

// UserIdleController detects when the user goes silent for too long after the
// bot stops speaking. When the configured idle timeout elapses without the user
// starting to speak, a UserIdleTimeoutFrame is pushed downstream.
//
// The idle timer:
//   - Starts after receiving BotStoppedSpeakingFrame
//   - Resets/cancels on UserStartedSpeakingFrame (user started speaking)
//   - Resets/cancels on BotStartedSpeakingFrame (bot started speaking again)
//   - Stays silent while a function call or background work is in progress
//   - Can be reconfigured at runtime via UserIdleTimeoutUpdateFrame
//
// A timeout of 0 (default) disables idle detection entirely.
type UserIdleController struct {
	*BaseProcessor

	mu       sync.Mutex
	timeout  time.Duration
	timer    *time.Timer
	timerGen uint64 // incremented on each new timer; goroutine checks to detect cancellation
	calls    map[string]struct{}
	work     map[string]struct{}
	owed     bool
}

// NewUserIdleController creates a new UserIdleController with the given idle timeout.
// A timeout of 0 disables idle detection.
func NewUserIdleController(timeout time.Duration) *UserIdleController {
	c := &UserIdleController{
		timeout: timeout,
		calls:   make(map[string]struct{}),
		work:    make(map[string]struct{}),
	}
	c.BaseProcessor = NewBaseProcessor("UserIdleController", c)
	return c
}

// HandleFrame processes frames to manage the idle timer state.
func (c *UserIdleController) HandleFrame(ctx context.Context, frame frames.Frame, direction frames.FrameDirection) error {
	switch f := frame.(type) {
	case *frames.BotStoppedSpeakingFrame:
		c.botStopped()

	case *frames.UserStartedSpeakingFrame, *frames.BotStartedSpeakingFrame:
		c.setOwed(false)
		c.cancelIdleTimer()

	case *frames.FunctionCallsStartedFrame:
		for _, call := range f.FunctionCalls {
			c.track(c.calls, call.ToolCallID, true)
		}
		c.cancelIdleTimer()

	case *frames.FunctionCallInProgressFrame:
		c.track(c.calls, f.ToolCallID, true)
		c.cancelIdleTimer()

	case *frames.FunctionCallResultFrame:
		if f.Properties == nil || f.Properties.IsFinal {
			c.track(c.calls, f.ToolCallID, false)
		}

	case *frames.FunctionCallCancelFrame:
		c.track(c.calls, f.ToolCallID, false)

	case *frames.BackgroundWorkStartedFrame:
		c.track(c.work, f.WorkID, true)
		c.cancelIdleTimer()

	case *frames.BackgroundWorkFinishedFrame:
		if c.track(c.work, f.WorkID, false) && c.resumable() {
			c.startIdleTimer()
		}

	case *frames.UserIdleTimeoutUpdateFrame:
		c.mu.Lock()
		c.timeout = f.Timeout
		c.mu.Unlock()
		logger.Debug("[%s] Idle timeout updated to %v", c.Name(), f.Timeout)
	}

	// All frames pass through unchanged
	return c.PushFrame(frame, direction)
}

func (c *UserIdleController) botStopped() {
	c.mu.Lock()
	c.owed = true
	busy := len(c.calls) > 0 || len(c.work) > 0
	c.mu.Unlock()
	if !busy {
		c.startIdleTimer()
	}
}

func (c *UserIdleController) setOwed(owed bool) {
	c.mu.Lock()
	c.owed = owed
	c.mu.Unlock()
}

func (c *UserIdleController) track(set map[string]struct{}, id string, add bool) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if add {
		set[id] = struct{}{}
		return true
	}
	if _, ok := set[id]; !ok {
		return false
	}
	delete(set, id)
	return true
}

func (c *UserIdleController) resumable() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.owed && len(c.calls) == 0 && len(c.work) == 0
}

// startIdleTimer starts (or restarts) the idle detection timer.
// If timeout is 0, this is a no-op.
func (c *UserIdleController) startIdleTimer() {
	c.mu.Lock()
	defer c.mu.Unlock()

	// Cancel any existing timer first
	if c.timer != nil {
		c.timer.Stop()
		c.timer = nil
	}

	if c.timeout <= 0 {
		return
	}

	// Increment generation so any in-flight goroutine from a previous timer
	// sees a stale generation and exits without pushing a frame.
	c.timerGen++
	gen := c.timerGen
	timeout := c.timeout

	c.timer = time.AfterFunc(timeout, func() {
		c.mu.Lock()
		// If the generation doesn't match, this timer was cancelled or superseded.
		if gen != c.timerGen {
			c.mu.Unlock()
			return
		}
		c.timer = nil
		c.mu.Unlock()

		logger.Info("[%s] User idle timeout fired after %v", c.Name(), timeout)
		if err := c.PushFrame(frames.NewUserIdleTimeoutFrame(), frames.Downstream); err != nil {
			logger.Error("[%s] Failed to push UserIdleTimeoutFrame: %v", c.Name(), err)
		}
	})

	logger.Debug("[%s] Idle timer started (%v)", c.Name(), timeout)
}

// cancelIdleTimer stops the idle timer if it's running.
func (c *UserIdleController) cancelIdleTimer() {
	c.mu.Lock()
	defer c.mu.Unlock()

	// Bump generation to invalidate any in-flight timer goroutine.
	c.timerGen++
	if c.timer != nil {
		c.timer.Stop()
		c.timer = nil
		logger.Debug("[%s] Idle timer cancelled", c.Name())
	}
}
