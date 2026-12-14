package llmservice

import (
	"context"
	"sync"
	"sync/atomic"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
)

type speculationGate struct {
	mu        sync.Mutex
	running   *generation
	spec      *generation
	held      []frames.Frame
	confirmed *llm.Context
	withdrawn map[*llm.Context]struct{}
}

const maxRememberedWithdrawals = 16

type generation struct {
	context   *llm.Context
	request   *llm.Context
	discarded bool
	cancel    context.CancelFunc
	cut       atomic.Bool
}

func (s *Service) pushAll(out []frames.Frame) {
	for _, f := range out {
		_ = s.PushFrame(f, frames.Downstream)
	}
}

func (s *Service) beginGeneration(ctx context.Context, f *frames.LLMContextFrame) (context.Context, *generation, func()) {
	g := &s.gate
	g.mu.Lock()
	var superseded *llm.Context
	if g.spec != nil {
		if !f.Speculation {
			superseded = g.spec.context
		}
		s.pushAll(g.withdraw(g.spec.context))
	}
	gen := &generation{request: f.Context}
	if _, early := g.withdrawn[f.Context]; f.Speculation && early {
		delete(g.withdrawn, f.Context)
		g.mu.Unlock()
		logger.Debug("[%s] speculative request withdrawn before it ran, skipping it", s.Name())
		s.broadcastCancel(f.Context)
		return ctx, nil, func() {}
	}
	if f.Speculation {
		switch f.Context {
		case g.confirmed:
			g.confirmed = nil
		default:
			gen.context = f.Context
			g.spec = gen
		}
	}
	ctx, gen.cancel = context.WithCancel(ctx)
	g.running = gen
	g.mu.Unlock()
	s.inference.Store(gen)
	if superseded != nil {
		logger.Debug("[%s] a new inference superseded the held speculative response", s.Name())
		s.broadcastCancel(superseded)
	}
	return ctx, gen, func() {
		g.mu.Lock()
		if g.running == gen {
			g.running = nil
		}
		g.mu.Unlock()
		s.inference.CompareAndSwap(gen, nil)
		gen.cancel()
	}
}

func (s *Service) cancelInference(c *llm.Context) bool {
	gen := s.inference.Load()
	if gen == nil || gen.request != c {
		return false
	}
	gen.cut.Store(true)
	gen.cancel()
	return true
}

func (s *Service) broadcastCancel(c *llm.Context) {
	s.broadcast(func() frames.Frame {
		f := frames.NewUserTurnResponseCancelFrame()
		f.Context = c
		return f
	})
}

func (s *Service) emitGenerated(frame frames.Frame) {
	g := &s.gate
	g.mu.Lock()
	defer g.mu.Unlock()
	gen := g.running
	switch {
	case gen != nil && gen.discarded:
		s.pushAll(usageOnly([]frames.Frame{frame}))
	case gen != nil && gen == g.spec:
		g.held = append(g.held, frame)
	default:
		_ = s.PushFrame(frame, frames.Downstream)
	}
}

func (s *Service) pushVerdict(frame frames.Frame, direction frames.FrameDirection) error {
	if direction != frames.Downstream {
		return s.PushFrame(frame, direction)
	}
	g := &s.gate
	g.mu.Lock()
	defer g.mu.Unlock()
	var out []frames.Frame
	switch f := frame.(type) {
	case *frames.UserTurnResponseCancelFrame:
		out = g.withdraw(f.Context)
	case *frames.UserTurnSpeculationConfirmedFrame:
		out = g.release(f.Context)
	case *frames.EndFrame, *frames.StopFrame:
		s.pushAll(g.withdraw(nil))
		return s.PushFrame(frame, direction)
	default:
		out = g.withdraw(nil)
	}
	err := s.PushFrame(frame, direction)
	s.pushAll(out)
	return err
}

func (s *Service) withdrawSpeculation(reason string) bool {
	g := &s.gate
	g.mu.Lock()
	gen := g.running
	if gen == nil || gen.context == nil {
		g.mu.Unlock()
		return false
	}
	if gen.discarded {
		g.mu.Unlock()
		return true
	}
	if g.spec != gen {
		g.mu.Unlock()
		return false
	}
	s.pushAll(g.withdraw(gen.context))
	g.mu.Unlock()
	logger.Debug("[%s] withdrawing the speculative response: %s", s.Name(), reason)
	s.broadcastCancel(gen.context)
	return true
}

func (g *speculationGate) release(c *llm.Context) []frames.Frame {
	if g.spec == nil || g.spec.context != c {
		g.confirmed = c
		return nil
	}
	logger.Debug("speculative response confirmed, releasing %d frames", len(g.held))
	out := g.held
	g.spec, g.held = nil, nil
	return out
}

func (g *speculationGate) withdraw(c *llm.Context) []frames.Frame {
	spec := g.spec
	if spec == nil || (c != nil && spec.context != c) {
		if c != nil {
			if g.withdrawn == nil || len(g.withdrawn) >= maxRememberedWithdrawals {
				g.withdrawn = make(map[*llm.Context]struct{})
			}
			g.withdrawn[c] = struct{}{}
		}
		return nil
	}
	logger.Debug("speculative response withdrawn, discarding %d frames", len(g.held))
	spec.discarded = true
	if spec.cancel != nil {
		spec.cancel()
	}
	out := usageOnly(g.held)
	g.spec, g.held = nil, nil
	return out
}

func usageOnly(held []frames.Frame) []frames.Frame {
	var usage []frames.MetricsData
	for _, f := range held {
		m, ok := f.(*frames.MetricsFrame)
		if !ok {
			continue
		}
		for _, d := range m.Data {
			if _, ok := d.(frames.LLMUsageMetricsData); ok {
				usage = append(usage, d)
			}
		}
	}
	if len(usage) == 0 {
		return nil
	}
	return []frames.Frame{frames.NewMetricsFrame(usage...)}
}
