package sip

import (
	"context"
	"sync"
	"sync/atomic"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/processors"
)

type InputProcessor struct {
	*processors.BaseProcessor
	call *Call

	startOnce sync.Once
	started   atomic.Bool
	ending    atomic.Bool
	rate      atomic.Int64
}

func newInputProcessor(c *Call) *InputProcessor {
	p := &InputProcessor{call: c}
	p.BaseProcessor = processors.NewBaseProcessor("SIPInput", p)
	return p
}

func (p *InputProcessor) HandleFrame(ctx context.Context, frame frames.Frame, direction frames.FrameDirection) error {
	switch f := frame.(type) {
	case *frames.StartFrame:
		err := p.PushFrame(frame, direction)
		p.startOnce.Do(func() {
			rate := p.call.params.AudioInSampleRate
			if rate == 0 {
				rate = f.AudioInSampleRate
			}
			if rate <= 0 {
				rate = wireRate
			}
			p.rate.Store(int64(rate))
			p.started.Store(true)
			close(p.call.startedCh)
			select {
			case <-p.call.done:
				go p.call.disconnected()
			default:
			}
		})
		return err
	case *frames.EndFrame, *frames.CancelFrame:
		p.ending.Store(true)
	}
	return p.PushFrame(frame, direction)
}

func (p *InputProcessor) targetRate() int { return int(p.rate.Load()) }

func (p *InputProcessor) deliverAudio(f *frames.AudioFrame) {
	if p.ending.Load() {
		return
	}
	_ = p.PushFrame(f, frames.Downstream)
}

func (p *InputProcessor) deliverDTMF(k frames.KeypadEntry) {
	if !p.started.Load() || p.ending.Load() {
		return
	}
	_ = p.PushFrame(frames.NewInputDTMFFrame(k), frames.Downstream)
}
