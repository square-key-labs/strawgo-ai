package aggregators

import (
	"sync"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/audio/turn"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/turns"
	"github.com/square-key-labs/strawgo-ai/src/turns/user_start"
	"github.com/square-key-labs/strawgo-ai/src/turns/user_stop"
)

const DefaultUserTurnStopTimeout = 5 * time.Second

type userTurnHooks struct {
	started           func(strategy user_start.UserTurnStartStrategy, enableInterruptions bool)
	stopped           func(timedOut, confirmed bool)
	speculate         func(user_stop.UserTurnSpeculation)
	cancelSpeculation func()
	resetAggregation  func()
	backchannel       func(text string)
	restoreText       func(text string)
	wake              func()
	turnMetrics       func(turn.TurnMetrics)
}

type userTurnController struct {
	strategies  turns.UserTurnStrategies
	stopTimeout time.Duration
	hooks       userTurnHooks
	now         func() time.Time

	userSpeaking        bool
	turnActive          bool
	muted               bool
	stopPending         bool
	enableInterruptions bool
	lastActivity        time.Time
	speculating         bool

	timerMu sync.Mutex
	timer   *time.Timer
	armedAt time.Time
	closed  bool
}

func newUserTurnController(strategies turns.UserTurnStrategies, stopTimeout time.Duration, hooks userTurnHooks) *userTurnController {
	c := &userTurnController{
		stopTimeout: stopTimeout,
		hooks:       hooks,
		now:         time.Now,
	}
	c.setStrategies(strategies)
	return c
}

func (c *userTurnController) setStrategies(strategies turns.UserTurnStrategies) {
	c.strategies = strategies
	for _, s := range strategies.StopStrategies {
		if w, ok := s.(user_stop.Waker); ok {
			w.SetWake(c.hooks.wake)
		}
	}
}

func (c *userTurnController) setMuted(muted bool) {
	c.muted = muted
}

func (c *userTurnController) active() bool {
	return c.turnActive
}

func (c *userTurnController) process(frame frames.Frame) {
	now := c.now()
	stopAfterSpeech := false
	resumed := false
	withdrawn := false

	switch frame.(type) {
	case *frames.UserStartedSpeakingFrame, *frames.VADUserStartedSpeakingFrame:
		c.userSpeaking = true
		c.stopPending = false
		c.lastActivity = now
		resumed = c.speculating
	case *frames.ProposedUserStartedSpeakingFrame:
		resumed = c.speculating
	case *frames.UserTurnResponseCancelFrame:
		c.speculating = false
	case *frames.InterruptionFrame:
		withdrawn = c.speculating
	case *frames.UserStoppedSpeakingFrame, *frames.VADUserStoppedSpeakingFrame:
		c.userSpeaking = false
		c.lastActivity = now
		stopAfterSpeech = c.stopPending
	case *frames.TranscriptionFrame, *frames.InterimTranscriptionFrame:
		c.lastActivity = now
	}

	var starter user_start.UserTurnStartStrategy
	reset := false
	var backchannels []string
	var restored string
	for _, s := range c.strategies.StartStrategies {
		starts := s.ShouldStart(frame) && starter == nil && !c.turnActive && !c.muted
		if starts {
			starter = s
		}
		if r, ok := s.(user_start.TranscriptRestorer); ok {
			if text, ok := r.TakeRestoredText(); ok && starts {
				restored = text
			}
		}
		if r, ok := s.(user_start.AggregationResetter); ok && r.ConsumeAggregationReset() {
			reset = true
		}
		if d, ok := s.(user_start.BackchannelDetector); ok {
			if text, ok := d.TakeBackchannel(); ok {
				backchannels = append(backchannels, text)
			}
		}
	}
	switch {
	case starter != nil:
		if restored != "" && c.hooks.restoreText != nil {
			c.hooks.restoreText(restored)
		}
		c.startTurn(starter, now)
	case !c.turnActive && !c.muted:
		if reset {
			c.hooks.resetAggregation()
		}
		if len(backchannels) > 0 {
			c.withdrawSpeculation(false)
			for _, text := range backchannels {
				if c.hooks.backchannel != nil {
					c.hooks.backchannel(text)
				}
			}
		}
	}

	stopFrames := []any{frame}
	if restored != "" {
		stopFrames = []any{frames.NewTranscriptionFrame(restored, true), frame}
	}
	decided := false
	for _, s := range c.strategies.StopStrategies {
		for _, f := range stopFrames {
			if s.ShouldStop(f) {
				decided = true
			}
		}
		if r, ok := s.(user_stop.TurnMetricsReporter); ok && c.hooks.turnMetrics != nil {
			if m, ok := r.TakeTurnMetrics(); ok {
				c.hooks.turnMetrics(m)
			}
		}
		if sp, ok := s.(user_stop.Speculator); ok {
			c.applySpeculation(sp)
		}
	}

	switch {
	case resumed:
		c.withdrawSpeculation(true)
	case withdrawn:
		c.withdrawSpeculation(false)
	}

	switch {
	case decided && c.turnActive:
		if c.userSpeaking {
			c.stopPending = true
		} else {
			c.endTurn(false)
		}
	case stopAfterSpeech:
		c.endTurn(false)
	}

	if c.turnActive && !c.userSpeaking && c.stopTimeout > 0 && !c.strategyScheduled() && !now.Before(c.lastActivity.Add(c.stopTimeout)) {
		c.endTurn(true)
	}

	c.reschedule(now)
}

func (c *userTurnController) trackSpeaking(frame frames.Frame) {
	now := c.now()
	switch frame.(type) {
	case *frames.UserStartedSpeakingFrame, *frames.VADUserStartedSpeakingFrame:
		c.userSpeaking = true
		if c.speculating {
			c.withdrawSpeculation(true)
		}
	case *frames.UserStoppedSpeakingFrame, *frames.VADUserStoppedSpeakingFrame:
		c.userSpeaking = false
		for _, s := range c.strategies.StartStrategies {
			s.ShouldStart(frame)
		}
		if c.stopPending {
			c.endTurn(false)
		}
	default:
		return
	}
	c.lastActivity = now
	c.reschedule(now)
}

func (c *userTurnController) startTurn(s user_start.UserTurnStartStrategy, now time.Time) {
	c.turnActive = true
	c.stopPending = false
	c.speculating = false
	c.enableInterruptions = s.EnableInterruptions()
	c.lastActivity = now
	for _, st := range c.strategies.StartStrategies {
		st.Reset()
		if lc, ok := st.(user_stop.TurnLifecycle); ok {
			lc.HandleUserTurnStarted()
		}
	}
	for _, st := range c.strategies.StopStrategies {
		if lc, ok := st.(user_stop.TurnLifecycle); ok {
			lc.HandleUserTurnStarted()
		}
	}
	c.hooks.started(s, c.enableInterruptions)
	for _, st := range c.strategies.StopStrategies {
		if sp, ok := st.(user_stop.Speculator); ok {
			c.applySpeculation(sp)
		}
	}
}

func (c *userTurnController) endTurn(timedOut bool) {
	if !c.turnActive {
		return
	}
	c.turnActive = false
	c.stopPending = false
	for _, st := range c.strategies.StartStrategies {
		if lc, ok := st.(user_stop.TurnLifecycle); ok {
			lc.HandleUserTurnStopped()
		}
	}
	confirmed := false
	for _, st := range c.strategies.StopStrategies {
		if sp, ok := st.(user_stop.Speculator); ok && c.speculating && sp.ConfirmsSpeculation() {
			confirmed = true
		}
	}
	for _, st := range c.strategies.StopStrategies {
		if lc, ok := st.(user_stop.TurnLifecycle); ok {
			lc.HandleUserTurnStopped()
		} else {
			st.Reset()
		}
		if sp, ok := st.(user_stop.Speculator); ok {
			c.applySpeculation(sp)
		}
	}
	if c.speculating && !confirmed {
		c.withdrawSpeculation(true)
	}
	c.speculating = false
	c.hooks.stopped(timedOut, confirmed)
}

func (c *userTurnController) applySpeculation(sp user_stop.Speculator) {
	start, cancel := sp.TakeSpeculation()
	if cancel && c.speculating {
		c.speculating = false
		if c.hooks.cancelSpeculation != nil {
			c.hooks.cancelSpeculation()
		}
	}
	if start != nil && c.turnActive && c.hooks.speculate != nil {
		c.speculating = true
		c.hooks.speculate(*start)
	}
}

func (c *userTurnController) withdrawSpeculation(broadcast bool) {
	c.speculating = false
	cancel := frames.NewUserTurnResponseCancelFrame()
	for _, st := range c.strategies.StopStrategies {
		if sp, ok := st.(user_stop.Speculator); ok {
			st.ShouldStop(cancel)
			sp.TakeSpeculation()
		}
	}
	if broadcast && c.hooks.cancelSpeculation != nil {
		c.hooks.cancelSpeculation()
	}
}

func (c *userTurnController) strategyScheduled() bool {
	for _, s := range c.strategies.StopStrategies {
		if sch, ok := s.(user_stop.Scheduler); ok {
			if _, pending := sch.NextDeadline(); pending {
				return true
			}
		}
	}
	return false
}

func (c *userTurnController) nextWake() time.Time {
	var next time.Time
	for _, s := range c.strategies.StartStrategies {
		if sch, ok := s.(user_stop.Scheduler); ok && !c.turnActive && !c.muted {
			if t, pending := sch.NextDeadline(); pending && (next.IsZero() || t.Before(next)) {
				next = t
			}
		}
	}
	for _, s := range c.strategies.StopStrategies {
		if sch, ok := s.(user_stop.Scheduler); ok {
			if t, pending := sch.NextDeadline(); pending && (next.IsZero() || t.Before(next)) {
				next = t
			}
		}
		if sp, ok := s.(user_stop.Speculator); ok {
			if t, pending := sp.SpeculationDeadline(); pending && (next.IsZero() || t.Before(next)) {
				next = t
			}
		}
	}
	if c.turnActive && !c.userSpeaking && c.stopTimeout > 0 {
		if t := c.lastActivity.Add(c.stopTimeout); next.IsZero() || t.Before(next) {
			next = t
		}
	}
	return next
}

func (c *userTurnController) reschedule(now time.Time) {
	next := c.nextWake()

	c.timerMu.Lock()
	defer c.timerMu.Unlock()
	if c.closed {
		return
	}
	if !c.armedAt.IsZero() && !now.Before(c.armedAt) {
		c.armedAt = time.Time{}
	}
	if next.Equal(c.armedAt) {
		return
	}
	if next.IsZero() {
		if c.timer != nil {
			c.timer.Stop()
		}
		c.armedAt = time.Time{}
		return
	}
	d := next.Sub(now)
	if d < 0 {
		d = 0
	}
	if c.timer == nil {
		c.timer = time.AfterFunc(d, c.hooks.wake)
	} else {
		c.timer.Reset(d)
	}
	c.armedAt = next
}

func (c *userTurnController) close() {
	c.timerMu.Lock()
	c.closed = true
	if c.timer != nil {
		c.timer.Stop()
	}
	c.timerMu.Unlock()
	for _, st := range c.strategies.StopStrategies {
		st.Reset()
	}
}
