package sip

import (
	"bytes"
	"context"
	"encoding/binary"
	"sync"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/audio"
	"github.com/square-key-labs/strawgo-ai/src/audio/g711"
	pcmpkg "github.com/square-key-labs/strawgo-ai/src/audio/pcm"
	"github.com/square-key-labs/strawgo-ai/src/audio/resample"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	"github.com/square-key-labs/strawgo-ai/src/serializers"
)

type outKind uint8

const (
	itemAudio outKind = iota
	itemFrame
	itemEnd
)

type outItem struct {
	kind  outKind
	pcm   []byte
	ctx   context.Context
	frame frames.Frame
}

func alive(ctx context.Context) bool {
	return ctx == nil || ctx.Err() == nil
}

type OutputProcessor struct {
	*processors.BaseProcessor
	call *Call

	queue     chan outItem
	urgent    chan []frames.KeypadEntry
	interrupt chan struct{}

	senderCancel context.CancelFunc
	senderDone   chan struct{}

	rs      *resample.Resampler
	rsIn    int
	rsDirty bool
	rsTail  []int16
	lastCtx context.Context
	scratch []byte

	finishOnce sync.Once
}

func newOutputProcessor(c *Call) *OutputProcessor {
	p := &OutputProcessor{
		call:      c,
		queue:     make(chan outItem, outputQueueSize),
		urgent:    make(chan []frames.KeypadEntry, 16),
		interrupt: make(chan struct{}, 1),
	}
	p.BaseProcessor = processors.NewBaseProcessor("SIPOutput", p, processors.WithConcurrentSystemFrames())
	return p
}

func (p *OutputProcessor) QueueFrame(frame frames.Frame, direction frames.FrameDirection) error {
	err := p.BaseProcessor.QueueFrame(frame, direction)
	if _, ok := frame.(*frames.InterruptionFrame); ok && direction == frames.Downstream {
		select {
		case p.interrupt <- struct{}{}:
		default:
		}
	}
	return err
}

func (p *OutputProcessor) HandleFrame(ctx context.Context, frame frames.Frame, direction frames.FrameDirection) error {
	if direction == frames.Upstream {
		return p.PushFrame(frame, direction)
	}
	switch f := frame.(type) {
	case *frames.StartFrame:
		err := p.PushFrame(frame, direction)
		p.onStart()
		return err
	case *frames.CancelFrame:
		p.cancelSender()
		p.finish(frame)
		return p.PushFrame(frame, direction)
	case *frames.EndFrame:
		p.finish(frame)
		return p.PushFrame(frame, direction)
	case *frames.OutputDTMFUrgentFrame:
		p.sendUrgent(f.Buttons)
		return nil
	}
	if frames.IsSystem(frame) {
		return p.PushFrame(frame, direction)
	}
	switch f := frame.(type) {
	case *frames.TTSAudioFrame:
		return p.handleAudio(ctx, f)
	case *frames.AudioFrame:
		return p.PushFrame(frame, direction)
	case *frames.TTSStoppedFrame:
		p.flushResampler(ctx)
	}
	if p.senderDone == nil {
		if f, ok := frame.(*frames.TransferCallFrame); ok {
			go p.transfer(f)
		}
		return p.PushFrame(frame, direction)
	}
	if frame.SurvivesInterruption() {
		p.enqueue(p.Context(), outItem{kind: itemFrame, frame: frame})
		return nil
	}
	p.enqueue(ctx, outItem{kind: itemFrame, frame: frame, ctx: ctx})
	return nil
}

func (p *OutputProcessor) onStart() {
	if p.senderDone != nil {
		return
	}
	pc := newPacer(p)
	ctx, cancel := context.WithCancel(p.Context())
	p.senderCancel = cancel
	p.senderDone = pc.done
	go pc.run(ctx)
}

func (p *OutputProcessor) cancelSender() {
	if p.senderCancel != nil {
		p.senderCancel()
	}
}

func (p *OutputProcessor) dropItem(it outItem) {
	if f, ok := it.frame.(*frames.TransferCallFrame); ok {
		p.dropTransfer(f)
	}
}

func (p *OutputProcessor) dropTransfer(f *frames.TransferCallFrame) {
	if f.Claim() {
		f.Complete(serializers.ErrCallEnded)
		return
	}
	f.Complete(serializers.ErrTransferCancelled)
}

func (p *OutputProcessor) drainQueue() {
	for {
		select {
		case it := <-p.queue:
			p.dropItem(it)
		default:
			return
		}
	}
}

func (p *OutputProcessor) enqueue(ctx context.Context, it outItem) {
	select {
	case p.queue <- it:
		select {
		case <-p.senderDone:
			p.drainQueue()
		default:
		}
	case <-ctx.Done():
		p.dropItem(it)
	case <-p.senderDone:
		p.dropItem(it)
	}
}

func (p *OutputProcessor) sendUrgent(buttons []frames.KeypadEntry) {
	if p.senderDone == nil {
		return
	}
	select {
	case p.urgent <- buttons:
	case <-p.senderDone:
	case <-p.Context().Done():
	}
}

func (p *OutputProcessor) transfer(f *frames.TransferCallFrame) {
	if !f.Claim() {
		f.Complete(serializers.ErrTransferCancelled)
		return
	}
	c := p.call
	c.mu.Lock()
	hdrs := c.transferHeaders
	c.mu.Unlock()
	ctx, cancel := context.WithTimeout(context.WithoutCancel(p.Context()), c.params.TransferTimeout+c.params.HangupTimeout)
	err := c.transfer(ctx, f.Destination, hdrs)
	cancel()
	err = logger.RedactError(err)
	if err != nil {
		c.log.Warn("transfer: %v", err)
	} else {
		c.log.Info("call %s transferred", c.CallID())
	}
	f.Complete(err)
	_ = p.PushFrame(frames.NewTransferCallResultFrame(f.Destination, err), frames.Upstream)
}

func (p *OutputProcessor) resetResampler() {
	p.rsDirty = false
	if p.rs != nil {
		p.rs.Reset()
	}
}

func (p *OutputProcessor) trackEpoch(ctx context.Context) {
	if p.lastCtx != ctx {
		if p.lastCtx != nil && p.lastCtx.Err() != nil {
			p.resetResampler()
		}
		p.lastCtx = ctx
	}
}

func (p *OutputProcessor) flushResampler(ctx context.Context) {
	p.trackEpoch(ctx)
	if ctx.Err() != nil {
		p.resetResampler()
		return
	}
	if !p.rsDirty || p.rs == nil {
		return
	}
	p.rsDirty = false
	p.rsTail = p.rs.Flush(p.rsTail[:0])
	if len(p.rsTail) == 0 || p.senderDone == nil {
		return
	}
	p.enqueue(ctx, outItem{kind: itemAudio, pcm: pcmpkg.FromInt16(nil, p.rsTail), ctx: ctx})
}

func (p *OutputProcessor) handleAudio(ctx context.Context, f *frames.TTSAudioFrame) error {
	p.trackEpoch(ctx)
	if ctx.Err() != nil || p.senderDone == nil || len(f.Data) == 0 {
		return nil
	}
	pcm, err := p.toPCM(f)
	if err != nil {
		return p.PushError("output audio conversion failed", err, false)
	}
	p.enqueue(ctx, outItem{kind: itemAudio, pcm: pcm, ctx: ctx, frame: f})
	return nil
}

func (p *OutputProcessor) toPCM(f *frames.TTSAudioFrame) ([]byte, error) {
	codec := audio.CodecLinear16
	if f.HasMetadata() {
		c, _ := f.Metadata()["codec"].(string)
		codec = audio.NormalizeCodec(c)
	}
	rate := f.SampleRate
	if rate <= 0 {
		rate = wireRate
	}
	src := f.Data
	if codec != audio.CodecLinear16 || f.Channels > 1 {
		pcm, err := audio.DecodePCM16(p.scratch[:0], f.Data, codec)
		if err != nil {
			return nil, err
		}
		if f.Channels > 1 {
			pcm = downmix(pcm, f.Channels)
		}
		p.scratch = pcm
		src = pcm
	}
	if rate == wireRate {
		return bytes.Clone(src[:len(src)&^1]), nil
	}
	if p.rs == nil || p.rsIn != rate {
		rs, err := resample.New(rate, wireRate)
		if err != nil {
			return nil, err
		}
		p.rs, p.rsIn = rs, rate
		p.rsDirty = false
	}
	p.rsDirty = p.rsDirty || len(src) > 1
	return p.rs.ProcessBytes(make([]byte, 0, 2*p.rs.MaxOutput(len(src)/2)), src), nil
}

func downmix(pcm []byte, channels int) []byte {
	frameBytes := 2 * channels
	n := len(pcm) / frameBytes
	out := pcm[:0]
	for i := 0; i < n; i++ {
		sum := 0
		for c := 0; c < channels; c++ {
			sum += int(int16(binary.LittleEndian.Uint16(pcm[i*frameBytes+2*c:])))
		}
		out = binary.LittleEndian.AppendUint16(out, uint16(int16(sum/channels)))
	}
	return out
}

func (p *OutputProcessor) finish(frame frames.Frame) {
	p.finishOnce.Do(func() {
		if p.senderDone != nil {
			if _, end := frame.(*frames.EndFrame); end {
				select {
				case p.queue <- outItem{kind: itemEnd}:
				case <-p.senderDone:
				case <-p.Context().Done():
				}
			}
			select {
			case <-p.senderDone:
			case <-p.Context().Done():
				p.cancelSender()
				<-p.senderDone
			}
		}
		if err := p.call.Close(); err != nil {
			p.call.log.Warn("hangup: %v", err)
		}
	})
}

type pacer struct {
	out  *OutputProcessor
	c    *Call
	done chan struct{}

	chunkBytes int
	buf        []byte
	mem        []byte
	bufCtx     context.Context
	held       outItem
	hasHeld    bool
	silence    []byte
	encBuf     []byte

	nextSend time.Time
	timer    *time.Timer
	armed    bool
	marker   bool

	dtmf     []byte
	dtmfTick int
	dtmfWarn bool

	speaking       bool
	lastSpeakingAt time.Time
	quiet          time.Duration
}

func newPacer(out *OutputProcessor) *pacer {
	chunk := 2 * chunkSamples
	t := time.NewTimer(time.Hour)
	t.Stop()
	mem := make([]byte, 4*chunk)
	return &pacer{
		out:        out,
		c:          out.call,
		done:       make(chan struct{}),
		chunkBytes: chunk,
		silence:    make([]byte, chunk),
		buf:        mem[:0],
		mem:        mem,
		timer:      t,
		marker:     true,
	}
}

func (p *pacer) run(ctx context.Context) {
	defer p.out.drainQueue()
	defer close(p.done)
	defer p.shutdown()
	for {
		if p.progress(ctx) {
			return
		}
		p.arm()
		var queueC <-chan outItem
		if !p.hasHeld && len(p.buf) < p.chunkBytes {
			queueC = p.out.queue
		}
		select {
		case <-ctx.Done():
			return
		case <-p.out.interrupt:
			p.onInterrupt()
		case buttons := <-p.out.urgent:
			p.queueDTMF(buttons)
		case it := <-queueC:
			p.accept(it)
		case <-p.timer.C:
			p.armed = false
			p.tick()
		}
	}
}

func (p *pacer) shutdown() {
	p.timer.Stop()
	p.botStopped()
	if p.hasHeld {
		p.out.dropItem(p.held)
	}
}

func (p *pacer) progress(ctx context.Context) bool {
	for p.hasHeld {
		if !alive(p.held.ctx) {
			p.held, p.hasHeld = outItem{}, false
			continue
		}
		if p.held.kind == itemAudio {
			it := p.held
			p.held, p.hasHeld = outItem{}, false
			p.accept(it)
			continue
		}
		if !alive(p.bufCtx) {
			p.buf = p.buf[:0]
		}
		if len(p.buf) > 0 || len(p.dtmf) > 0 {
			if r := len(p.buf) % p.chunkBytes; r != 0 {
				p.push(p.silence[:p.chunkBytes-r])
			}
			return false
		}
		it := p.held
		p.held, p.hasHeld = outItem{}, false
		if it.kind == itemEnd {
			p.waitTick(ctx)
			return true
		}
		p.handleFrame(it)
	}
	return false
}

func (p *pacer) waitTick(ctx context.Context) {
	if !p.armed {
		return
	}
	select {
	case <-p.timer.C:
	case <-ctx.Done():
	}
	p.armed = false
}

func (p *pacer) arm() {
	if p.armed {
		return
	}
	now := time.Now()
	if p.nextSend.IsZero() || now.Sub(p.nextSend) > 2*audioChunk {
		p.nextSend = now
	}
	p.timer.Reset(p.nextSend.Sub(now))
	p.armed = true
}

func (p *pacer) accept(it outItem) {
	if !alive(it.ctx) {
		return
	}
	if it.kind != itemAudio {
		p.held, p.hasHeld = it, true
		return
	}
	if !alive(p.bufCtx) {
		p.buf = p.buf[:0]
	}
	p.bufCtx = it.ctx
	p.push(it.pcm)
	if it.frame != nil {
		_ = p.out.PushFrame(it.frame, frames.Downstream)
	}
}

func (p *pacer) push(b []byte) {
	if n := len(p.buf); n+len(b) > cap(p.buf) {
		if head := cap(p.mem) - cap(p.buf); head >= n && n+len(b) <= cap(p.mem) {
			p.buf = p.mem[:copy(p.mem, p.buf)]
		} else {
			p.buf = append(p.buf[:n:n], b...)
			p.mem = p.buf[:cap(p.buf)]
			return
		}
	}
	p.buf = append(p.buf, b...)
}

func (p *pacer) consume() {
	p.buf = p.buf[p.chunkBytes:]
	if len(p.buf) == 0 {
		p.buf = p.mem[:0]
	}
}

func (p *pacer) tick() {
	now := time.Now()
	p.nextSend = p.nextSend.Add(audioChunk)
	if len(p.dtmf) > 0 {
		p.writeDTMF()
		return
	}
	if !alive(p.bufCtx) {
		p.buf = p.buf[:0]
	}
	if len(p.buf) >= p.chunkBytes {
		p.writeAudio(p.buf[:p.chunkBytes])
		p.consume()
		p.onSpeech(now)
		return
	}
	p.writeAudio(p.silence)
	if p.speaking {
		p.quiet += audioChunk
		if p.quiet >= p.c.params.BotStopTimeout {
			p.botStopped()
		}
	}
}

func (p *pacer) writeAudio(pcm []byte) {
	cs := p.c.codecs.Load()
	if cs.send.name == "" {
		return
	}
	if cs.send.name == codecPCMA {
		p.encBuf = g711.PCM16ToAlaw(p.encBuf[:0], pcm)
	} else {
		p.encBuf = g711.PCM16ToUlaw(p.encBuf[:0], pcm)
	}
	if err := p.c.media.writeRTP(p.encBuf, cs.send.pt, p.marker, uint32(len(p.encBuf))); err != nil {
		p.c.log.Debug("write rtp: %v", err)
		return
	}
	p.marker = false
}

func (p *pacer) queueDTMF(buttons []frames.KeypadEntry) {
	for _, b := range buttons {
		if ev, ok := dtmfEvent(b); ok {
			p.dtmf = append(p.dtmf, ev)
		}
	}
}

func (p *pacer) writeDTMF() {
	cs := p.c.codecs.Load()
	if !cs.hasDTMF {
		if !p.dtmfWarn {
			p.dtmfWarn = true
			p.c.log.Warn("call %s: telephone-event not negotiated, dropping DTMF", p.c.CallID())
		}
		p.dtmf, p.dtmfTick = p.dtmf[:0], 0
		return
	}
	step := p.dtmfTick
	p.dtmfTick++
	if step < dtmfToneTicks {
		end := step == dtmfToneTicks-1
		payload := dtmfPayload(p.encBuf[:0], p.dtmf[0], end, uint16((step+1)*chunkSamples))
		repeats := 1
		if end {
			repeats = dtmfEndRepeats
		}
		for i := 0; i < repeats; i++ {
			if err := p.c.media.writeRTP(payload, cs.dtmf, step == 0 && i == 0, 0); err != nil {
				p.c.log.Debug("write dtmf: %v", err)
			}
		}
		if end {
			p.c.media.delay(uint32(dtmfToneTicks * chunkSamples))
		}
		return
	}
	p.writeAudio(p.silence)
	if step >= dtmfToneTicks+dtmfGapTicks-1 {
		p.dtmf = p.dtmf[:copy(p.dtmf, p.dtmf[1:])]
		p.dtmfTick = 0
	}
}

func (p *pacer) handleFrame(it outItem) {
	switch f := it.frame.(type) {
	case *frames.TTSStoppedFrame:
		p.botStopped()
	case *frames.OutputDTMFFrame:
		p.queueDTMF(f.Buttons)
	case *frames.TransferCallFrame:
		go p.out.transfer(f)
	}
	if alive(it.ctx) {
		_ = p.out.PushFrame(it.frame, frames.Downstream)
	}
}

func (p *pacer) onSpeech(now time.Time) {
	p.quiet = 0
	if !p.speaking {
		p.speaking = true
		p.lastSpeakingAt = time.Time{}
		p.broadcast(func() frames.Frame { return frames.NewBotStartedSpeakingFrame() })
	}
	if now.Sub(p.lastSpeakingAt) >= botSpeakingPeriod {
		p.lastSpeakingAt = now
		p.broadcast(func() frames.Frame { return frames.NewBotSpeakingFrame() })
	}
}

func (p *pacer) botStopped() {
	if !p.speaking {
		return
	}
	p.speaking = false
	p.quiet = 0
	p.broadcast(func() frames.Frame { return frames.NewBotStoppedSpeakingFrame() })
}

func (p *pacer) broadcast(ctor func() frames.Frame) {
	_ = p.out.BroadcastFrame(context.Background(), ctor)
}

func (p *pacer) onInterrupt() {
	if !alive(p.bufCtx) {
		p.buf = p.buf[:0]
	}
	if p.hasHeld && !alive(p.held.ctx) {
		p.held, p.hasHeld = outItem{}, false
	}
	defer func() {
		if len(p.buf) == 0 {
			p.botStopped()
		}
	}()
	for !p.hasHeld {
		select {
		case it := <-p.out.queue:
			if it.kind == itemEnd || alive(it.ctx) {
				p.held, p.hasHeld = it, true
			}
		default:
			return
		}
	}
}
