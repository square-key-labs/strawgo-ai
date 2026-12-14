package aggregators

import (
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
)

type fakeTimer struct {
	at      time.Time
	fire    func()
	stopped bool
}

func (t *fakeTimer) Stop() bool {
	was := !t.stopped
	t.stopped = true
	return was
}

type fakeClock struct {
	mu     sync.Mutex
	now    time.Time
	timers []*fakeTimer
}

func (c *fakeClock) after(d time.Duration, f func()) stopper {
	c.mu.Lock()
	defer c.mu.Unlock()
	t := &fakeTimer{at: c.now.Add(d), fire: f}
	c.timers = append(c.timers, t)
	return t
}

func (c *fakeClock) time() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	var due []*fakeTimer
	c.timers = slices.DeleteFunc(c.timers, func(t *fakeTimer) bool {
		if t.stopped || !t.at.After(c.now) {
			if !t.stopped {
				due = append(due, t)
			}
			return true
		}
		return false
	})
	c.mu.Unlock()
	for _, t := range due {
		t.fire()
	}
}

type idleStep struct {
	frame frames.Frame
	wait  time.Duration
}

func idleFrame(f frames.Frame) idleStep   { return idleStep{frame: f} }
func elapse(d time.Duration) idleStep     { return idleStep{wait: d} }
func callsStarted(ids ...string) idleStep { return idleFrame(startedFrame(ids...)) }

func startedFrame(ids ...string) frames.Frame {
	infos := make([]frames.FunctionCallInfo, len(ids))
	for i, id := range ids {
		infos[i] = frames.FunctionCallInfo{ToolCallID: id, FunctionName: "f"}
	}
	return frames.NewFunctionCallsStartedFrame(infos)
}

func result(id string) idleStep {
	return idleFrame(frames.NewFunctionCallResultFrame(id, "f", "ok", nil))
}

func TestUserIdleController(t *testing.T) {
	const idle, waiting = 10 * time.Second, 5 * time.Second
	botTurn := []idleStep{idleFrame(frames.NewBotStartedSpeakingFrame()), idleFrame(frames.NewBotStoppedSpeakingFrame())}
	cases := []struct {
		name  string
		steps []idleStep
		want  []string
	}{
		{"idle after the bot's turn", append(botTurn, elapse(idle)), []string{"idle"}},
		{"duplicate result keeps the other call pending", []idleStep{
			callsStarted("a", "b"), result("a"), result("a"),
			idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(2 * idle),
		}, nil},
		{"result of a call never seen starting settles nothing", []idleStep{
			callsStarted("a"), result("cancel-1"),
			idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(2 * idle),
		}, nil},
		{"async call then silence is waiting, not idle", []idleStep{
			idleFrame(frames.NewBotStartedSpeakingFrame()), callsStarted("a"),
			idleFrame(frames.NewBackgroundWorkStartedFrame("a")),
			idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(waiting), elapse(idle),
		}, []string{"waiting 5s"}},
		{"async result spoken, then idle", []idleStep{
			callsStarted("a"), idleFrame(frames.NewBackgroundWorkStartedFrame("a")),
			idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(waiting),
			result("a"), idleFrame(frames.NewBackgroundWorkFinishedFrame("a")),
			idleFrame(frames.NewBotStartedSpeakingFrame()), idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(idle),
		}, []string{"waiting 5s", "idle"}},
		{"backend work starting in silence replaces the idle timer", []idleStep{
			idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(idle / 2),
			idleFrame(frames.NewBackgroundWorkStartedFrame("job")), elapse(idle),
		}, []string{"waiting 15s"}},
		{"interruption holds both timers until the user turn ends", []idleStep{
			idleFrame(frames.NewBackgroundWorkStartedFrame("job")),
			idleFrame(frames.NewBotStartedSpeakingFrame()), idleFrame(frames.NewUserStartedSpeakingFrame()),
			idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(2 * idle),
			idleFrame(frames.NewUserStoppedSpeakingFrame()),
			idleFrame(frames.NewBotStartedSpeakingFrame()), idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(waiting),
		}, []string{"waiting 5s"}},
		{"work finishing while the bot speaks leaves idle", []idleStep{
			idleFrame(frames.NewBackgroundWorkStartedFrame("job")), idleFrame(frames.NewBotStartedSpeakingFrame()),
			idleFrame(frames.NewBackgroundWorkFinishedFrame("job")), idleFrame(frames.NewBotStoppedSpeakingFrame()),
			elapse(waiting), elapse(idle),
		}, []string{"idle"}},
		{"work finishing in silence hands over to idle", []idleStep{
			idleFrame(frames.NewBackgroundWorkStartedFrame("job")), idleFrame(frames.NewBotStoppedSpeakingFrame()),
			elapse(waiting - time.Second), idleFrame(frames.NewBackgroundWorkFinishedFrame("job")), elapse(idle),
		}, []string{"idle"}},
		{"unknown work finishing changes nothing", []idleStep{
			idleFrame(frames.NewBackgroundWorkStartedFrame("job")), idleFrame(frames.NewBotStoppedSpeakingFrame()),
			idleFrame(frames.NewBackgroundWorkFinishedFrame("other")), elapse(waiting),
		}, []string{"waiting 5s"}},
		{"silent marker starts the interval over", []idleStep{
			idleFrame(frames.NewBackgroundWorkStartedFrame("job")), idleFrame(frames.NewBotStoppedSpeakingFrame()),
			elapse(waiting), idleFrame(frames.NewLLMMarkerResponseFrame("", "", "silent", nil)),
			elapse(waiting - time.Second), idleFrame(frames.NewLLMMarkerResponseFrame("", "", "other", nil)),
			elapse(time.Second),
		}, []string{"waiting 5s", "waiting 10s"}},
		{"waiting timeout update applies at once", []idleStep{
			idleFrame(frames.NewBackgroundWorkStartedFrame("job")), idleFrame(frames.NewBotStoppedSpeakingFrame()),
			idleFrame(frames.NewUserWaitingTimeoutUpdateFrame(time.Second)), elapse(time.Second),
			idleFrame(frames.NewUserWaitingTimeoutUpdateFrame(0)), idleFrame(frames.NewLLMMarkerResponseFrame("", "", "silent", nil)), elapse(idle),
		}, []string{"waiting 1s"}},
		{"async result that runs the LLM leaves idle to the reply", []idleStep{
			idleFrame(frames.NewUserStartedSpeakingFrame()), idleFrame(frames.NewUserStoppedSpeakingFrame()),
			callsStarted("a"), idleFrame(frames.NewBackgroundWorkStartedFrame("a")),
			result("a"), idleFrame(frames.NewBackgroundWorkFinishedFrame("a")), elapse(2 * idle),
			idleFrame(frames.NewBotStartedSpeakingFrame()), idleFrame(frames.NewBotStoppedSpeakingFrame()), elapse(idle),
		}, []string{"idle"}},
		{"async result that does not run the LLM hands over to idle", []idleStep{
			callsStarted("a"), idleFrame(frames.NewBackgroundWorkStartedFrame("a")),
			idleFrame(frames.NewFunctionCallResultFrame("a", "f", "ok", new(bool))),
			idleFrame(frames.NewBackgroundWorkFinishedFrame("a")), elapse(idle),
		}, []string{"idle"}},
		{"idle timeout update leaves waiting alone", []idleStep{
			idleFrame(frames.NewBackgroundWorkStartedFrame("job")), idleFrame(frames.NewBotStoppedSpeakingFrame()),
			idleFrame(frames.NewUserIdleTimeoutUpdateFrame(time.Second)), elapse(waiting),
		}, []string{"waiting 5s"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			clock := &fakeClock{now: time.Unix(0, 0)}
			var mu sync.Mutex
			var got []string
			record := func(s string) {
				mu.Lock()
				got = append(got, s)
				mu.Unlock()
			}
			c := NewUserIdleController(idle, func() { record("idle") })
			c.after, c.now = clock.after, clock.time
			c.SetUserWaiting(waiting, func(quiet time.Duration) { record(fmt.Sprintf("waiting %v", quiet)) })
			for _, s := range tc.steps {
				if s.frame != nil {
					c.ProcessFrame(s.frame)
				} else {
					clock.advance(s.wait)
				}
			}
			mu.Lock()
			defer mu.Unlock()
			if !slices.Equal(got, tc.want) {
				t.Fatalf("events = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestUserIdleOnClientConnected(t *testing.T) {
	const idle = 10 * time.Second
	connected := idleFrame(frames.NewClientConnectedFrame())
	cases := []struct {
		name  string
		on    bool
		steps []idleStep
		want  int
	}{
		{"off by default", false, []idleStep{connected, elapse(idle)}, 0},
		{"quiet user after connect is idle", true, []idleStep{connected, elapse(idle)}, 1},
		{"bot speaking first cancels the wait", true, []idleStep{connected, idleFrame(frames.NewBotStartedSpeakingFrame()), elapse(idle)}, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			clock := &fakeClock{now: time.Unix(0, 0)}
			var fired int
			c := NewUserIdleController(idle, func() { fired++ })
			c.after, c.now = clock.after, clock.time
			c.SetIdleOnClientConnected(tc.on)
			for _, s := range tc.steps {
				if s.frame != nil {
					c.ProcessFrame(s.frame)
				} else {
					clock.advance(s.wait)
				}
			}
			if fired != tc.want {
				t.Fatalf("idle fired %d times, want %d", fired, tc.want)
			}
		})
	}
}
