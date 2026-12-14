package stt

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/processors"
)

const (
	DefaultSampleRate  = 16000
	DefaultTTFBTimeout = 2 * time.Second
	DefaultTTFSP99     = time.Second
)

type Transcript struct {
	Text      string
	Final     bool
	Finalized bool
	Language  string
	Runs      []SpeakerRun
}

type SpeakerRun struct {
	Speaker string
	Text    string
}

type Sink interface {
	Transcript(t Transcript)
	Push(frame frames.Frame, direction frames.FrameDirection)
	Error(err error, fatal bool)
}

type StreamingProvider interface {
	Connect(ctx context.Context, sink Sink) error
	SendAudio(audio []byte)
	Disconnect(graceful bool)
}

type SegmentedProvider interface {
	Transcribe(ctx context.Context, wav []byte) (Transcript, error)
}

type Finalizer interface {
	Finalize()
}

type RequestFinalizer interface {
	Finalize() bool
}

type SettingsApplier interface {
	ApplySettings(settings frames.STTSettings) error
}

type SettingsDeltaApplier interface {
	ApplySettingsDelta(delta frames.STTSettings) error
}

type Options struct {
	Provider        string
	Settings        frames.STTSettings
	SampleRate      int
	BytesPerSample  int
	TTFSP99         time.Duration
	TTFBTimeout     time.Duration
	DropAudio       bool
	PreRoll         time.Duration
	TrailingSilence time.Duration
	MaxSegment      time.Duration
	SegmentQueue    int
}

type Base struct {
	*processors.BaseProcessor

	opts      Options
	stream    StreamingProvider
	segmented *segmenter
	log       *logger.Logger

	settingsMu sync.RWMutex
	settings   frames.STTSettings
	sampleRate atomic.Int64

	started      bool
	stopped      bool
	userSpeaking bool
	muted        atomic.Bool

	metricsMu    sync.Mutex
	ttfbStart    time.Time
	ttfbPending  bool
	ttfbReported bool
	lastFinal    time.Time
	ttfbTimer    *time.Timer

	pendingAudioBytes atomic.Int64

	finalizeMu        sync.Mutex
	finalizeRequested bool
	finalizeStale     bool
	finalizeAnswered  bool

	transformsMu sync.RWMutex
	transforms   []*textTransform

	speakersMu sync.Mutex
	speakers   map[string]*frames.TranscriptionSpeaker
}

func NewStreaming(name string, provider StreamingProvider, opts Options) *Base {
	b := newBase(name, opts)
	b.stream = provider
	return b
}

func NewSegmented(name string, provider SegmentedProvider, opts Options) *Base {
	b := newBase(name, opts)
	b.segmented = newSegmenter(b, provider)
	return b
}

func newBase(name string, opts Options) *Base {
	if opts.BytesPerSample <= 0 {
		opts.BytesPerSample = 2
	}
	if opts.TTFBTimeout <= 0 {
		opts.TTFBTimeout = DefaultTTFBTimeout
	}
	if opts.TTFSP99 <= 0 {
		opts.TTFSP99 = DefaultTTFSP99
	}
	b := &Base{
		opts:     opts,
		settings: opts.Settings,
		log:      logger.WithPrefix(name),
	}
	b.sampleRate.Store(int64(opts.SampleRate))
	b.BaseProcessor = processors.NewBaseProcessor(name, b)
	return b
}

func (b *Base) Settings() frames.STTSettings {
	b.settingsMu.RLock()
	defer b.settingsMu.RUnlock()
	return b.settings
}

func (b *Base) UpdateSettings(delta frames.STTSettings) error {
	b.settingsMu.Lock()
	b.settings = b.settings.Merge(delta)
	current := b.settings
	b.settingsMu.Unlock()
	switch applier := b.provider().(type) {
	case SettingsDeltaApplier:
		return applier.ApplySettingsDelta(delta)
	case SettingsApplier:
		return applier.ApplySettings(current)
	}
	return nil
}

func (b *Base) SetLanguage(language string) {
	if err := b.UpdateSettings(frames.STTSettings{Language: language}); err != nil {
		b.log.Warn("language update failed: %v", err)
	}
}

func (b *Base) SetModel(model string) {
	if err := b.UpdateSettings(frames.STTSettings{Model: model}); err != nil {
		b.log.Warn("model update failed: %v", err)
	}
}

func (b *Base) SampleRate() int {
	if rate := int(b.sampleRate.Load()); rate > 0 {
		return rate
	}
	return DefaultSampleRate
}

func (b *Base) RequestFinalize() {
	b.finalizeMu.Lock()
	b.finalizeRequested, b.finalizeStale = true, false
	b.finalizeMu.Unlock()
}

func (b *Base) acceptFinalized(confirmationOnly bool) bool {
	b.finalizeMu.Lock()
	defer b.finalizeMu.Unlock()
	switch {
	case b.finalizeRequested:
		b.finalizeRequested, b.finalizeAnswered = false, true
	case b.finalizeStale:
		b.finalizeStale = false
		return false
	case confirmationOnly || b.finalizeAnswered:
		return false
	}
	return true
}

func (b *Base) Muted() bool {
	return b.muted.Load()
}

func (b *Base) provider() any {
	if b.stream != nil {
		return b.stream
	}
	if b.segmented != nil {
		return b.segmented.provider
	}
	return nil
}

func (b *Base) HandleFrame(ctx context.Context, frame frames.Frame, direction frames.FrameDirection) error {
	switch f := frame.(type) {
	case *frames.AudioFrame:
		if direction == frames.Downstream {
			b.processAudio(f)
			if b.opts.DropAudio {
				return nil
			}
		}
	case *frames.StartFrame:
		if err := b.PushFrame(f, direction); err != nil {
			return err
		}
		b.start()
		if b.opts.Provider != "" {
			return b.PushFrame(frames.NewSTTMetadataFrame(b.opts.Provider, b.opts.TTFSP99), frames.Downstream)
		}
		return nil
	case *frames.EndFrame:
		b.stop(true)
	case *frames.CancelFrame:
		b.stop(false)
	case *frames.VADUserStartedSpeakingFrame:
		b.userStarted()
	case *frames.UserStartedSpeakingFrame:
		if direction == frames.Downstream {
			b.userStarted()
		}
	case *frames.VADUserStoppedSpeakingFrame:
		end := f.Timestamp
		if end.IsZero() {
			end = time.Now()
		}
		b.userStopped(end.Add(-time.Duration(f.StopSecs * float64(time.Second))))
	case *frames.UserStoppedSpeakingFrame:
		if direction == frames.Downstream {
			b.userStopped(time.Now())
		}
	case *frames.STTMuteFrame:
		b.muted.Store(f.Mute)
		if f.Mute && b.segmented != nil {
			b.segmented.dropPreroll()
		}
		return nil
	case *frames.STTUpdateSettingsFrame:
		if f.Service != nil && f.Service.Name() != b.Name() {
			break
		}
		if err := b.UpdateSettings(f.Delta); err != nil {
			b.pushError("settings update failed", err, false)
		}
		return nil
	case *frames.InterruptionFrame:
		b.cancelTTFB()
	}
	return b.PushFrame(frame, direction)
}

func (b *Base) start() {
	if b.started {
		return
	}
	b.started = true
	if b.opts.SampleRate <= 0 {
		rate := b.StartConfig().AudioInSampleRate
		if rate <= 0 {
			rate = DefaultSampleRate
		}
		b.sampleRate.Store(int64(rate))
	}
	ctx := b.Context()
	if b.stream != nil {
		if err := b.stream.Connect(ctx, sink{b}); err != nil {
			b.pushError("STT connect failed", err, false)
		}
	}
	if b.segmented != nil {
		b.segmented.start(ctx)
	}
}

func (b *Base) stop(graceful bool) {
	if b.stopped {
		return
	}
	b.stopped = true
	b.cancelTTFB()
	if !b.started {
		return
	}
	if b.stream != nil {
		b.stream.Disconnect(graceful)
	}
	if b.segmented != nil {
		b.segmented.stop(graceful)
	}
}

func (b *Base) processAudio(f *frames.AudioFrame) {
	if b.stopped || len(f.Data) == 0 || b.muted.Load() {
		return
	}
	if !b.started {
		b.start()
	}
	b.pendingAudioBytes.Add(int64(len(f.Data)))
	if b.stream != nil {
		b.stream.SendAudio(f.Data)
	}
	if b.segmented != nil {
		b.segmented.append(f.Data)
	}
}

func (b *Base) userStarted() {
	if b.userSpeaking {
		return
	}
	b.userSpeaking = true
	b.finalizeMu.Lock()
	b.finalizeStale = b.finalizeRequested
	b.finalizeRequested, b.finalizeAnswered = false, false
	b.finalizeMu.Unlock()
	b.cancelTTFB()
	if b.segmented != nil {
		b.segmented.begin()
	}
}

func (b *Base) userStopped(speechEnd time.Time) {
	if !b.userSpeaking {
		return
	}
	b.userSpeaking = false
	b.armTTFB(speechEnd)
	switch finalizer := b.stream.(type) {
	case RequestFinalizer:
		b.RequestFinalize()
		if !finalizer.Finalize() {
			b.finalizeMu.Lock()
			b.finalizeRequested = false
			b.finalizeMu.Unlock()
		}
	case Finalizer:
		b.RequestFinalize()
		finalizer.Finalize()
	}
	if b.segmented != nil {
		b.segmented.end()
	}
}

func (b *Base) metricsBase() frames.MetricsBase {
	return frames.MetricsBase{Processor: b.Name(), Model: b.Settings().Model}
}

func (b *Base) armTTFB(start time.Time) {
	if !b.StartConfig().EnableMetrics {
		return
	}
	b.metricsMu.Lock()
	defer b.metricsMu.Unlock()
	if b.ttfbReported && b.StartConfig().ReportOnlyInitialTTFB {
		return
	}
	b.ttfbStart = start
	b.ttfbPending = true
	b.lastFinal = time.Time{}
	if b.ttfbTimer == nil {
		b.ttfbTimer = time.AfterFunc(b.opts.TTFBTimeout, b.ttfbTimeout)
	} else {
		b.ttfbTimer.Reset(b.opts.TTFBTimeout)
	}
}

func (b *Base) cancelTTFB() {
	b.metricsMu.Lock()
	b.ttfbPending = false
	if b.ttfbTimer != nil {
		b.ttfbTimer.Stop()
	}
	b.metricsMu.Unlock()
}

func (b *Base) ttfbTimeout() {
	b.metricsMu.Lock()
	if !b.ttfbPending {
		b.metricsMu.Unlock()
		return
	}
	b.ttfbPending = false
	start, last := b.ttfbStart, b.lastFinal
	if last.After(start) {
		b.ttfbReported = true
	}
	b.metricsMu.Unlock()
	if last.After(start) {
		b.emitMetrics(frames.TTFBMetricsData{MetricsBase: b.metricsBase(), Value: last.Sub(start)})
	}
}

func (b *Base) onFinal(t Transcript) {
	now := time.Now()
	b.metricsMu.Lock()
	if !b.ttfbPending {
		b.metricsMu.Unlock()
		return
	}
	if !t.Finalized {
		b.lastFinal = now
		b.metricsMu.Unlock()
		return
	}
	b.ttfbPending = false
	b.ttfbReported = true
	if b.ttfbTimer != nil {
		b.ttfbTimer.Stop()
	}
	start := b.ttfbStart
	b.metricsMu.Unlock()
	if now.After(start) {
		b.emitMetrics(frames.TTFBMetricsData{MetricsBase: b.metricsBase(), Value: now.Sub(start)})
	}
}

func (b *Base) emitUsage() {
	if !b.StartConfig().EnableUsageMetrics {
		return
	}
	n := b.pendingAudioBytes.Swap(0)
	if n <= 0 {
		return
	}
	seconds := float64(n) / float64(b.SampleRate()*b.opts.BytesPerSample)
	b.emitMetrics(frames.STTUsageMetricsData{MetricsBase: b.metricsBase(), Value: frames.STTUsage{AudioSeconds: seconds}})
}

func (b *Base) emitMetrics(data frames.MetricsData) {
	_ = b.PushFrame(frames.NewMetricsFrame(data), frames.Downstream)
}

type sink struct {
	b *Base
}

func (s sink) Transcript(t Transcript) {
	if t.Text == "" {
		if t.Final && t.Finalized && s.b.acceptFinalized(true) {
			s.b.onFinal(t)
			_ = s.b.PushFrame(frames.NewTranscriptionFinalizedFrame(), frames.Downstream)
		}
		return
	}
	if !t.Final {
		f := frames.NewInterimTranscriptionFrame(s.b.transformText(t.Text, TranscriptionInterim), "")
		f.Language = t.Language
		_ = s.b.PushFrame(f, frames.Downstream)
		return
	}
	finalized := t.Finalized && s.b.acceptFinalized(false)
	runs := t.Runs
	if len(runs) == 0 {
		runs = []SpeakerRun{{Text: t.Text}}
	}
	s.b.onFinal(t)
	s.b.emitUsage()
	for i, run := range runs {
		f := frames.NewTranscriptionFrame(s.b.transformText(run.Text, TranscriptionFinal), true)
		f.Language = t.Language
		f.Finalized = finalized && i == len(runs)-1
		f.Speaker = s.b.speaker(run.Speaker)
		_ = s.b.PushFrame(f, frames.Downstream)
	}
}

func (b *Base) speaker(label string) *frames.TranscriptionSpeaker {
	if label == "" {
		return nil
	}
	b.speakersMu.Lock()
	defer b.speakersMu.Unlock()
	if sp, ok := b.speakers[label]; ok {
		return sp
	}
	if b.speakers == nil {
		b.speakers = map[string]*frames.TranscriptionSpeaker{}
	}
	sp := &frames.TranscriptionSpeaker{Label: label, Number: len(b.speakers) + 1}
	b.speakers[label] = sp
	return sp
}

type Word struct {
	Text    string
	Speaker string
}

func SpeakerRuns(transcript string, words []Word) []SpeakerRun {
	if transcript == "" || len(words) == 0 {
		return nil
	}
	type boundary struct {
		speaker string
		start   int
	}
	var bounds []boundary
	cursor := 0
	for _, w := range words {
		if w.Speaker == "" || w.Text == "" {
			return nil
		}
		i := strings.Index(transcript[cursor:], w.Text)
		if i < 0 {
			return nil
		}
		start := cursor + i
		switch {
		case len(bounds) == 0:
			bounds = append(bounds, boundary{w.Speaker, 0})
		case w.Speaker != bounds[len(bounds)-1].speaker:
			bounds = append(bounds, boundary{w.Speaker, start})
		}
		cursor = start + len(w.Text)
	}
	var runs []SpeakerRun
	for i, bd := range bounds {
		end := len(transcript)
		if i+1 < len(bounds) {
			end = bounds[i+1].start
		}
		if text := strings.TrimSpace(transcript[bd.start:end]); text != "" {
			runs = append(runs, SpeakerRun{Speaker: bd.speaker, Text: text})
		}
	}
	return runs
}

func (s sink) Push(frame frames.Frame, direction frames.FrameDirection) {
	if direction == frames.Downstream {
		s.b.transformFrame(frame)
	}
	_ = s.b.PushFrame(frame, direction)
}

func (s sink) Error(err error, fatal bool) {
	s.b.pushError(s.b.Name()+" error", err, fatal)
}

func (b *Base) pushError(msg string, err error, fatal bool) {
	f := frames.NewCategorizedErrorFrame(fmt.Errorf("%s: %w", msg, err), frames.ClassifyError(err))
	f.Fatal = fatal
	_ = b.PushErrorFrame(f)
}
