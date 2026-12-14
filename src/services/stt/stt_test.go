package stt

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"net"
	"sync"
	"testing"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/reconnect"
)

type fakeStream struct {
	mu          sync.Mutex
	sink        Sink
	audio       []byte
	connects    int
	disconnects []bool
	finalizes   int
	applied     []frames.STTSettings
	connectErr  error
	applyErr    error
	connected   chan struct{}
}

func newFakeStream() *fakeStream {
	return &fakeStream{connected: make(chan struct{})}
}

func (f *fakeStream) Connect(_ context.Context, sink Sink) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.connects++
	f.sink = sink
	if f.connects == 1 {
		close(f.connected)
	}
	return f.connectErr
}

func (f *fakeStream) SendAudio(audio []byte) {
	f.mu.Lock()
	f.audio = append(f.audio, audio...)
	f.mu.Unlock()
}

func (f *fakeStream) Disconnect(graceful bool) {
	f.mu.Lock()
	f.disconnects = append(f.disconnects, graceful)
	f.mu.Unlock()
}

func (f *fakeStream) Finalize() {
	f.mu.Lock()
	f.finalizes++
	f.mu.Unlock()
}

func (f *fakeStream) ApplySettings(s frames.STTSettings) error {
	f.mu.Lock()
	f.applied = append(f.applied, s)
	f.mu.Unlock()
	return f.applyErr
}

func (f *fakeStream) audioLen() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.audio)
}

func (f *fakeStream) getSink(t *testing.T) Sink {
	t.Helper()
	select {
	case <-f.connected:
	case <-time.After(guard):
		t.Fatal("provider never connected")
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.sink
}

func TestStreamingForwardsAudioToProviderAndDownstream(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	r.send(frames.NewAudioFrame(pcm(320, 1), 16000, 1))
	r.send(frames.NewAudioFrame(pcm(320, 2), 16000, 1))
	r.down.waitFor(t, "audio", atLeast[*frames.AudioFrame](2))
	p.mu.Lock()
	defer p.mu.Unlock()
	if !bytes.Equal(p.audio, append(pcm(320, 1), pcm(320, 2)...)) {
		t.Fatalf("provider audio length %d, content mismatch", len(p.audio))
	}
	if p.connects != 1 {
		t.Fatalf("connects = %d", p.connects)
	}
}

func TestStreamingDropAudioStopsForwarding(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{DropAudio: true}), nil)
	r.send(frames.NewAudioFrame(pcm(320, 1), 16000, 1))
	r.dataBarrier(t)
	if n := len(ofType[*frames.AudioFrame](r.down.snapshot())); n != 0 {
		t.Fatalf("audio forwarded with DropAudio: %d", n)
	}
	if p.audioLen() != 320 {
		t.Fatalf("provider got %d bytes", p.audioLen())
	}
}

func TestStreamingSampleRateFromStartFrame(t *testing.T) {
	p := newFakeStream()
	start := frames.NewStartFrame()
	start.AudioInSampleRate = 8000
	b := NewStreaming("stt", p, Options{})
	newRig(t, b, start)
	p.getSink(t)
	if b.SampleRate() != 8000 {
		t.Fatalf("sample rate = %d", b.SampleRate())
	}
}

func TestStreamingTranscriptsBecomeFrames(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)
	s.Transcript(Transcript{Text: ""})
	s.Transcript(Transcript{Text: "hel"})
	s.Transcript(Transcript{Text: "hello there", Final: true, Language: "en-US"})
	fs := r.down.waitFor(t, "transcripts", atLeast[*frames.TranscriptionFrame](1))
	interims := ofType[*frames.InterimTranscriptionFrame](fs)
	if len(interims) != 1 || interims[0].Text != "hel" {
		t.Fatalf("interim frames = %+v", interims)
	}
	ts := ofType[*frames.TranscriptionFrame](fs)
	if len(ts) != 1 {
		t.Fatalf("got %d transcription frames", len(ts))
	}
	if ts[0].Text != "hello there" || !ts[0].IsFinal || ts[0].Language != "en-US" || !ts[0].SurvivesInterruption() {
		t.Fatalf("final = %q final=%v lang=%q", ts[0].Text, ts[0].IsFinal, ts[0].Language)
	}
}

func TestSinkPushForwardsArbitraryFrames(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)
	s.Push(frames.NewUserStartedSpeakingFrame(), frames.Upstream)
	r.up.waitFor(t, "pushed frame", atLeast[*frames.UserStartedSpeakingFrame](1))
}

func TestMuteStopsAudioToProvider(t *testing.T) {
	p := newFakeStream()
	b := NewStreaming("stt", p, Options{})
	r := newRig(t, b, nil)
	r.send(frames.NewAudioFrame(pcm(100, 1), 16000, 1))
	r.dataBarrier(t)

	r.send(frames.NewSTTMuteFrame(true))
	r.systemBarrier(t)
	if !b.Muted() {
		t.Fatal("not muted")
	}
	r.send(frames.NewAudioFrame(pcm(100, 2), 16000, 1))
	r.dataBarrier(t)
	if p.audioLen() != 100 {
		t.Fatalf("muted audio reached provider: %d bytes", p.audioLen())
	}
	if n := len(ofType[*frames.AudioFrame](r.down.snapshot())); n != 2 {
		t.Fatalf("audio frames downstream = %d, want 2", n)
	}
	if n := len(ofType[*frames.STTMuteFrame](r.down.snapshot())); n != 0 {
		t.Fatal("mute frame forwarded")
	}

	r.send(frames.NewSTTMuteFrame(false))
	r.systemBarrier(t)
	r.send(frames.NewAudioFrame(pcm(100, 3), 16000, 1))
	r.dataBarrier(t)
	if p.audioLen() != 200 {
		t.Fatalf("unmuted audio not delivered: %d bytes", p.audioLen())
	}
}

type named string

func (n named) Name() string { return string(n) }

func TestSettingsUpdate(t *testing.T) {
	p := newFakeStream()
	b := NewStreaming("stt", p, Options{Settings: frames.STTSettings{Model: "nova", Language: "en"}})
	r := newRig(t, b, nil)

	r.send(frames.NewSTTUpdateSettingsFrame(frames.STTSettings{Language: "de"}))
	r.dataBarrier(t)
	if got := b.Settings(); got.Model != "nova" || got.Language != "de" {
		t.Fatalf("settings = %+v", got)
	}
	p.mu.Lock()
	if len(p.applied) != 1 || p.applied[0].Language != "de" || p.applied[0].Model != "nova" {
		t.Fatalf("applied = %+v", p.applied)
	}
	p.mu.Unlock()
	if n := len(ofType[*frames.STTUpdateSettingsFrame](r.down.snapshot())); n != 0 {
		t.Fatal("consumed settings frame forwarded")
	}

	other := frames.NewSTTUpdateSettingsFrame(frames.STTSettings{Language: "fr"})
	other.Service = named("someone-else")
	r.send(other)
	r.down.waitFor(t, "foreign settings forwarded", atLeast[*frames.STTUpdateSettingsFrame](1))
	if b.Settings().Language != "de" {
		t.Fatal("foreign settings applied")
	}

	b.SetModel("nova-3")
	if b.Settings().Model != "nova-3" {
		t.Fatal("SetModel ignored")
	}
}

func TestSettingsApplyErrorPushesError(t *testing.T) {
	p := newFakeStream()
	p.applyErr = errors.New("unsupported")
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	r.send(frames.NewSTTUpdateSettingsFrame(frames.STTSettings{Model: "x"}))
	fs := r.up.waitFor(t, "error", atLeast[*frames.ErrorFrame](1))
	if e := ofType[*frames.ErrorFrame](fs)[0]; e.Fatal || !errors.Is(e.Error, p.applyErr) {
		t.Fatalf("error frame = %+v", e)
	}
}

func TestProviderErrorBecomesErrorFrame(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)
	boom := errors.New("socket died")
	s.Error(boom, true)
	fs := r.up.waitFor(t, "error", atLeast[*frames.ErrorFrame](1))
	e := ofType[*frames.ErrorFrame](fs)[0]
	if !e.Fatal || !errors.Is(e.Error, boom) || e.Processor != "stt" {
		t.Fatalf("error frame = fatal:%v err:%v proc:%q", e.Fatal, e.Error, e.Processor)
	}
}

func TestConnectErrorBecomesErrorFrame(t *testing.T) {
	p := newFakeStream()
	p.connectErr = errors.New("auth failed")
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	fs := r.up.waitFor(t, "error", atLeast[*frames.ErrorFrame](1))
	if e := ofType[*frames.ErrorFrame](fs)[0]; !errors.Is(e.Error, p.connectErr) {
		t.Fatalf("error = %v", e.Error)
	}
}

func TestErrorFramesCarryCategory(t *testing.T) {
	p := newFakeStream()
	p.connectErr = &reconnect.HandshakeError{StatusCode: 401, Err: errors.New("bad handshake")}
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	fs := r.up.waitFor(t, "connect error", atLeast[*frames.ErrorFrame](1))
	if e := ofType[*frames.ErrorFrame](fs)[0]; e.Category != frames.ErrorCategoryAuthentication {
		t.Fatalf("connect error category = %q", e.Category)
	}
	p.getSink(t).Error(&net.OpError{Op: "read", Net: "tcp", Err: errors.New("reset")}, false)
	fs = r.up.waitFor(t, "sink error", atLeast[*frames.ErrorFrame](2))
	if e := ofType[*frames.ErrorFrame](fs)[1]; e.Category != frames.ErrorCategoryConnectivity || e.Fatal {
		t.Fatalf("sink error category = %q fatal=%v", e.Category, e.Fatal)
	}
}

func TestEndFrameForwardedAndProviderDisconnectedGracefully(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	p.getSink(t)
	r.send(frames.NewEndFrame())
	r.down.waitFor(t, "EndFrame", atLeast[*frames.EndFrame](1))
	r.send(frames.NewAudioFrame(pcm(100, 1), 16000, 1))
	r.dataBarrier(t)
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.disconnects) != 1 || !p.disconnects[0] {
		t.Fatalf("disconnects = %v", p.disconnects)
	}
	if len(p.audio) != 0 {
		t.Fatal("audio after EndFrame reached provider")
	}
}

func TestCancelFrameForwardedAndProviderDisconnected(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	p.getSink(t)
	r.send(frames.NewCancelFrame())
	r.down.waitFor(t, "CancelFrame", atLeast[*frames.CancelFrame](1))
	r.send(frames.NewCancelFrame())
	r.down.waitFor(t, "second CancelFrame", atLeast[*frames.CancelFrame](2))
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.disconnects) != 1 || p.disconnects[0] {
		t.Fatalf("disconnects = %v", p.disconnects)
	}
}

func TestMetadataFrameOnStart(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{Provider: "fake", TTFSP99: 700 * time.Millisecond}), nil)
	fs := r.down.waitFor(t, "metadata", atLeast[*frames.STTMetadataFrame](1))
	if ofType[*frames.STTMetadataFrame](fs)[0] == nil {
		t.Fatal("nil metadata frame")
	}
}

func speechTurn(t *testing.T, r *rig) {
	t.Helper()
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	stop := frames.NewVADUserStoppedSpeakingFrame(0)
	stop.Timestamp = time.Now()
	r.send(stop)
	r.systemBarrier(t)
}

func TestFinalizeCalledWhenUserStops(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	speechTurn(t, r)
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.finalizes != 1 {
		t.Fatalf("finalizes = %d", p.finalizes)
	}
}

func TestTTFBMetricOnFinalizedTranscript(t *testing.T) {
	p := newFakeStream()
	start := frames.NewStartFrame()
	start.EnableMetrics = true
	r := newRig(t, NewStreaming("stt", p, Options{Settings: frames.STTSettings{Model: "m1"}}), start)
	s := p.getSink(t)
	speechTurn(t, r)
	time.Sleep(5 * time.Millisecond)
	s.Transcript(Transcript{Text: "hi", Final: true, Finalized: true})
	fs := r.down.waitFor(t, "ttfb", func(fs []frames.Frame) bool { return len(metrics[frames.TTFBMetricsData](fs)) > 0 })
	m := metrics[frames.TTFBMetricsData](fs)[0]
	if m.Value < 5*time.Millisecond || m.Value > guard || m.Processor != "stt" || m.Model != "m1" {
		t.Fatalf("ttfb = %+v", m)
	}
	s.Transcript(Transcript{Text: "again", Final: true, Finalized: true})
	r.down.waitFor(t, "second transcript", atLeast[*frames.TranscriptionFrame](2))
	if n := len(metrics[frames.TTFBMetricsData](r.down.snapshot())); n != 1 {
		t.Fatalf("ttfb reported %d times for one turn", n)
	}
}

func TestTTFBFallsBackToTimeoutForUnfinalizedFinal(t *testing.T) {
	p := newFakeStream()
	start := frames.NewStartFrame()
	start.EnableMetrics = true
	r := newRig(t, NewStreaming("stt", p, Options{TTFBTimeout: 30 * time.Millisecond}), start)
	s := p.getSink(t)
	speechTurn(t, r)
	s.Transcript(Transcript{Text: "hi", Final: true})
	r.down.waitFor(t, "ttfb after timeout", func(fs []frames.Frame) bool { return len(metrics[frames.TTFBMetricsData](fs)) == 1 })
}

func TestNoMetricsWhenDisabled(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)
	r.send(frames.NewAudioFrame(pcm(3200, 1), 16000, 1))
	speechTurn(t, r)
	s.Transcript(Transcript{Text: "hi", Final: true, Finalized: true})
	r.down.waitFor(t, "transcript", atLeast[*frames.TranscriptionFrame](1))
	if n := len(metrics[frames.TTFBMetricsData](r.down.snapshot())) + len(metrics[frames.STTUsageMetricsData](r.down.snapshot())); n != 0 {
		t.Fatalf("metrics emitted while disabled: %d", n)
	}
}

func TestUsageMetricsCountAudioSeconds(t *testing.T) {
	p := newFakeStream()
	start := frames.NewStartFrame()
	start.EnableUsageMetrics = true
	r := newRig(t, NewStreaming("stt", p, Options{SampleRate: 16000}), start)
	s := p.getSink(t)
	for i := 0; i < 10; i++ {
		r.send(frames.NewAudioFrame(pcm(3200, 1), 16000, 1))
	}
	r.dataBarrier(t)
	s.Transcript(Transcript{Text: "x", Final: true})
	fs := r.down.waitFor(t, "usage", func(fs []frames.Frame) bool { return len(metrics[frames.STTUsageMetricsData](fs)) > 0 })
	if got := metrics[frames.STTUsageMetricsData](fs)[0].Value.AudioSeconds; got < 0.999 || got > 1.001 {
		t.Fatalf("audio seconds = %v, want 1", got)
	}
}

type fakeSegmented struct {
	mu    sync.Mutex
	wavs  [][]byte
	text  []string
	err   error
	delay time.Duration
}

func (f *fakeSegmented) Transcribe(ctx context.Context, wav []byte) (Transcript, error) {
	if f.delay > 0 {
		select {
		case <-time.After(f.delay):
		case <-ctx.Done():
			return Transcript{}, ctx.Err()
		}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.wavs = append(f.wavs, wav)
	if f.err != nil {
		return Transcript{}, f.err
	}
	n := len(f.wavs)
	text := "segment"
	if n <= len(f.text) {
		text = f.text[n-1]
	}
	return Transcript{Text: text, Language: "en"}, nil
}

func (f *fakeSegmented) all() [][]byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([][]byte(nil), f.wavs...)
}

func sendAudio(t *testing.T, r *rig, chunks int, v byte) {
	t.Helper()
	before := len(ofType[*frames.AudioFrame](r.down.snapshot()))
	for i := 0; i < chunks; i++ {
		r.send(frames.NewAudioFrame(pcm(320, v), 16000, 1))
	}
	r.down.waitFor(t, "audio forwarded", atLeast[*frames.AudioFrame](before+chunks))
}

func checkWAV(t *testing.T, wav []byte, rate int) []byte {
	t.Helper()
	if len(wav) < 44 || string(wav[0:4]) != "RIFF" || string(wav[8:16]) != "WAVEfmt " || string(wav[36:40]) != "data" {
		t.Fatalf("bad wav header % x", wav[:min(len(wav), 44)])
	}
	if got := binary.LittleEndian.Uint32(wav[24:]); int(got) != rate {
		t.Fatalf("wav rate = %d", got)
	}
	if ch := binary.LittleEndian.Uint16(wav[22:]); ch != 1 {
		t.Fatalf("channels = %d", ch)
	}
	n := binary.LittleEndian.Uint32(wav[40:])
	if int(n) != len(wav)-44 || binary.LittleEndian.Uint32(wav[4:]) != n+36 {
		t.Fatalf("wav sizes inconsistent: data=%d len=%d", n, len(wav))
	}
	return wav[44:]
}

func TestSegmentedSendsOneWAVPerVADSegment(t *testing.T) {
	p := &fakeSegmented{text: []string{"first", "second"}}
	start := frames.NewStartFrame()
	start.EnableMetrics = true
	r := newRig(t, NewSegmented("whisper", p, Options{SampleRate: 16000, PreRoll: 20 * time.Millisecond, TrailingSilence: -1}), start)

	sendAudio(t, r, 5, 9)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	sendAudio(t, r, 3, 1)
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))
	r.systemBarrier(t)

	sendAudio(t, r, 2, 7)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	sendAudio(t, r, 4, 2)
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))

	fs := r.down.waitFor(t, "two transcripts", atLeast[*frames.TranscriptionFrame](2))
	ts := ofType[*frames.TranscriptionFrame](fs)
	if ts[0].Text != "first" || ts[1].Text != "second" || !ts[0].IsFinal || !ts[1].IsFinal || ts[0].Language != "en" {
		t.Fatalf("transcripts = %q %q", ts[0].Text, ts[1].Text)
	}
	wavs := p.all()
	if len(wavs) != 2 {
		t.Fatalf("wavs = %d", len(wavs))
	}
	preroll := 640
	first := checkWAV(t, wavs[0], 16000)
	if want := append(pcm(preroll, 9), pcm(3*320, 1)...); !bytes.Equal(first, want) {
		t.Fatalf("segment 1: %d bytes, want %d", len(first), len(want))
	}
	second := checkWAV(t, wavs[1], 16000)
	if want := append(pcm(preroll, 7), pcm(4*320, 2)...); !bytes.Equal(second, want) {
		t.Fatalf("segment 2: %d bytes, want %d", len(second), len(want))
	}
	r.down.waitFor(t, "processing metrics", func(fs []frames.Frame) bool {
		return len(metrics[frames.ProcessingMetricsData](fs)) >= 2
	})
}

func TestSegmentedAppendsTrailingSilence(t *testing.T) {
	p := &fakeSegmented{}
	r := newRig(t, NewSegmented("whisper", p, Options{SampleRate: 16000, PreRoll: time.Millisecond, TrailingSilence: 10 * time.Millisecond}), nil)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	sendAudio(t, r, 1, 5)
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))
	r.down.waitFor(t, "transcript", atLeast[*frames.TranscriptionFrame](1))
	data := checkWAV(t, p.all()[0], 16000)
	if want := append(pcm(320, 5), make([]byte, 320)...); !bytes.Equal(data, want) {
		t.Fatalf("got %d bytes, want %d", len(data), len(want))
	}
}

func TestSegmentedNoSpeechNoRequest(t *testing.T) {
	p := &fakeSegmented{}
	r := newRig(t, NewSegmented("whisper", p, Options{SampleRate: 16000}), nil)
	sendAudio(t, r, 10, 1)
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))
	r.systemBarrier(t)
	r.send(frames.NewEndFrame())
	r.down.waitFor(t, "EndFrame", atLeast[*frames.EndFrame](1))
	if n := len(p.all()); n != 0 {
		t.Fatalf("transcribed %d segments without speech", n)
	}
}

func TestSegmentedEndFrameFlushesActiveSegment(t *testing.T) {
	p := &fakeSegmented{}
	r := newRig(t, NewSegmented("whisper", p, Options{SampleRate: 16000, TrailingSilence: -1}), nil)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	sendAudio(t, r, 2, 3)
	r.send(frames.NewEndFrame())
	r.down.waitFor(t, "EndFrame", atLeast[*frames.EndFrame](1))
	r.down.waitFor(t, "transcript", atLeast[*frames.TranscriptionFrame](1))
	if n := len(p.all()); n != 1 {
		t.Fatalf("segments = %d", n)
	}
}

func TestSegmentedErrorBecomesErrorFrame(t *testing.T) {
	p := &fakeSegmented{err: errors.New("http 500")}
	r := newRig(t, NewSegmented("whisper", p, Options{SampleRate: 16000}), nil)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	sendAudio(t, r, 1, 3)
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))
	fs := r.up.waitFor(t, "error", atLeast[*frames.ErrorFrame](1))
	if e := ofType[*frames.ErrorFrame](fs)[0]; !errors.Is(e.Error, p.err) || e.Fatal {
		t.Fatalf("error = %+v", e)
	}
}

func TestSegmentedErrorCarriesCategory(t *testing.T) {
	p := &fakeSegmented{err: &reconnect.HandshakeError{StatusCode: 429, Err: errors.New("slow down")}}
	r := newRig(t, NewSegmented("whisper", p, Options{SampleRate: 16000}), nil)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	sendAudio(t, r, 1, 3)
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))
	fs := r.up.waitFor(t, "error", atLeast[*frames.ErrorFrame](1))
	if e := ofType[*frames.ErrorFrame](fs)[0]; e.Category != frames.ErrorCategoryRateLimit {
		t.Fatalf("category = %q", e.Category)
	}
}

func TestSegmentedCancelAbortsInFlight(t *testing.T) {
	p := &fakeSegmented{delay: time.Minute}
	r := newRig(t, NewSegmented("whisper", p, Options{SampleRate: 16000}), nil)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	sendAudio(t, r, 1, 3)
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))
	r.systemBarrier(t)
	began := time.Now()
	r.send(frames.NewCancelFrame())
	r.down.waitFor(t, "CancelFrame", atLeast[*frames.CancelFrame](1))
	if d := time.Since(began); d > time.Second {
		t.Fatalf("cancel took %v", d)
	}
	if n := len(ofType[*frames.ErrorFrame](r.up.snapshot())); n != 0 {
		t.Fatal("cancelled request reported as error")
	}
}

func TestWAVHelpers(t *testing.T) {
	data := []byte{1, 2, 3, 4}
	w := WAV(data, 24000, 2)
	if !bytes.Equal(w[:44], WAVHeader(4, 24000, 2)) {
		t.Fatal("WAV header differs from WAVHeader")
	}
	if binary.LittleEndian.Uint32(w[28:]) != 24000*2*2 || binary.LittleEndian.Uint16(w[32:]) != 4 || binary.LittleEndian.Uint16(w[34:]) != 16 {
		t.Fatal("byte rate / block align / bits wrong")
	}
	if !bytes.Equal(w[44:], data) {
		t.Fatal("payload mismatch")
	}
}

func TestSegmentedDropsAudioReceivedWhileMuted(t *testing.T) {
	mute := func(r *rig, on bool) {
		r.send(frames.NewSTTMuteFrame(on))
		r.systemBarrier(t)
	}
	speak := func(r *rig, started bool) {
		if started {
			r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
		} else {
			r.send(frames.NewVADUserStoppedSpeakingFrame(0))
		}
		r.systemBarrier(t)
	}
	cases := []struct {
		name string
		run  func(r *rig)
		want [][]byte
	}{
		{"turn spoken while muted", func(r *rig) {
			mute(r, true)
			speak(r, true)
			sendAudio(t, r, 1, 3)
			speak(r, false)
		}, nil},
		{"mute in the middle of a segment", func(r *rig) {
			speak(r, true)
			sendAudio(t, r, 1, 2)
			mute(r, true)
			sendAudio(t, r, 1, 3)
			mute(r, false)
			sendAudio(t, r, 1, 4)
			speak(r, false)
		}, [][]byte{append(pcm(320, 2), pcm(320, 4)...)}},
		{"audio before a muted turn", func(r *rig) {
			sendAudio(t, r, 1, 1)
			mute(r, true)
			speak(r, true)
			sendAudio(t, r, 1, 3)
			speak(r, false)
		}, nil},
		{"unmuted before speech", func(r *rig) {
			sendAudio(t, r, 1, 1)
			mute(r, true)
			sendAudio(t, r, 1, 3)
			mute(r, false)
			sendAudio(t, r, 1, 4)
			speak(r, true)
			sendAudio(t, r, 1, 2)
			speak(r, false)
		}, [][]byte{append(pcm(320, 4), pcm(320, 2)...)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := &fakeSegmented{}
			r := newRig(t, NewSegmented("whisper", p, Options{SampleRate: 16000, TrailingSilence: -1}), nil)
			tc.run(r)
			r.send(frames.NewEndFrame())
			r.down.waitFor(t, "EndFrame", atLeast[*frames.EndFrame](1))
			r.down.waitFor(t, "transcripts", atLeast[*frames.TranscriptionFrame](len(tc.want)))
			got := p.all()
			if len(got) != len(tc.want) {
				t.Fatalf("segments = %d, want %d", len(got), len(tc.want))
			}
			for i, wav := range got {
				if data := checkWAV(t, wav, 16000); !bytes.Equal(data, tc.want[i]) {
					t.Fatalf("segment %d: %v, want %v", i, data[:min(len(data), 8)], tc.want[i][:8])
				}
			}
		})
	}
}

func TestTextTransformsRewriteTranscriptsByType(t *testing.T) {
	p := newFakeStream()
	b := NewStreaming("stt", p, Options{})
	r := newRig(t, b, nil)
	s := p.getSink(t)
	var kinds []TranscriptionType
	var mu sync.Mutex
	b.AddTextTransformer(func(text string, kind TranscriptionType) string {
		mu.Lock()
		kinds = append(kinds, kind)
		mu.Unlock()
		return text + "!"
	}, TranscriptionAny)
	remove := b.AddTextTransformer(func(text string, _ TranscriptionType) string { return "[redacted]" }, TranscriptionFinal)

	s.Transcript(Transcript{Text: "card 4111"})
	s.Transcript(Transcript{Text: "card 4111", Final: true})
	eager := frames.NewEagerTranscriptionFrame("card 4111", "")
	eager.Result = "raw"
	s.Push(eager, frames.Downstream)
	fs := r.down.waitFor(t, "eager", atLeast[*frames.EagerTranscriptionFrame](1))
	if got := ofType[*frames.InterimTranscriptionFrame](fs)[0].Text; got != "card 4111!" {
		t.Fatalf("interim = %q", got)
	}
	if got := ofType[*frames.TranscriptionFrame](fs)[0].Text; got != "[redacted]" {
		t.Fatalf("final = %q", got)
	}
	if e := ofType[*frames.EagerTranscriptionFrame](fs)[0]; e.Text != "[redacted]" || e.Result != nil {
		t.Fatalf("eager = %q result=%v", e.Text, e.Result)
	}
	mu.Lock()
	want := []TranscriptionType{TranscriptionInterim, TranscriptionFinal, TranscriptionFinal}
	if len(kinds) != 3 || kinds[0] != want[0] || kinds[1] != want[1] || kinds[2] != want[2] {
		t.Fatalf("kinds = %v", kinds)
	}
	mu.Unlock()

	remove()
	s.Transcript(Transcript{Text: "again", Final: true})
	fs = r.down.waitFor(t, "second final", atLeast[*frames.TranscriptionFrame](2))
	if got := ofType[*frames.TranscriptionFrame](fs)[1].Text; got != "again!" {
		t.Fatalf("after remove = %q", got)
	}
}

func TestEmptyFinalizeConfirmationPushesTranscriptionFinalized(t *testing.T) {
	p := newFakeStream()
	start := frames.NewStartFrame()
	start.EnableMetrics = true
	r := newRig(t, NewStreaming("stt", p, Options{}), start)
	s := p.getSink(t)

	s.Transcript(Transcript{Final: true, Finalized: true})
	r.dataBarrier(t)
	if n := len(ofType[*frames.TranscriptionFinalizedFrame](r.down.snapshot())); n != 0 {
		t.Fatalf("finalized pushed without a finalize request: %d", n)
	}

	speechTurn(t, r)
	s.Transcript(Transcript{Text: "hello", Final: true})
	s.Transcript(Transcript{Final: true, Finalized: true})
	s.Transcript(Transcript{Final: true, Finalized: true})
	fs := r.down.waitFor(t, "finalized", atLeast[*frames.TranscriptionFinalizedFrame](1))
	if len(metrics[frames.TTFBMetricsData](fs)) != 1 {
		t.Fatalf("ttfb not reported on the confirmation: %v", names(fs))
	}
	r.dataBarrier(t)
	if n := len(ofType[*frames.TranscriptionFinalizedFrame](r.down.snapshot())); n != 1 {
		t.Fatalf("finalized frames = %d", n)
	}

	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	s.Transcript(Transcript{Final: true, Finalized: true})
	r.dataBarrier(t)
	if n := len(ofType[*frames.TranscriptionFinalizedFrame](r.down.snapshot())); n != 1 {
		t.Fatalf("confirmation after speech resumed finalized a turn: %d", n)
	}
}

func TestSpeakerRunsFallBackToOneUnsplitTranscript(t *testing.T) {
	if runs := SpeakerRuns("a b", []Word{{Text: "a", Speaker: "1"}, {Text: "b"}}); runs != nil {
		t.Fatalf("runs with an unlabelled word = %v", runs)
	}
	if runs := SpeakerRuns("a b", []Word{{Text: "a", Speaker: "1"}, {Text: "zz", Speaker: "2"}}); runs != nil {
		t.Fatalf("runs with an unmatched word = %v", runs)
	}
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)
	s.Transcript(Transcript{Text: "one", Final: true, Finalized: true, Runs: []SpeakerRun{{Speaker: "B", Text: "one"}}})
	s.Transcript(Transcript{Text: "two three", Final: true, Runs: []SpeakerRun{{Speaker: "A", Text: "two"}, {Speaker: "B", Text: "three"}}})
	s.Transcript(Transcript{Text: "four", Final: true})
	fs := r.down.waitFor(t, "four frames", atLeast[*frames.TranscriptionFrame](4))
	ts := ofType[*frames.TranscriptionFrame](fs)
	if ts[0].Speaker.Number != 1 || ts[1].Speaker.Number != 2 || ts[2].Speaker != ts[0].Speaker || ts[3].Speaker != nil {
		t.Fatalf("speakers = %+v %+v %+v %+v", ts[0].Speaker, ts[1].Speaker, ts[2].Speaker, ts[3].Speaker)
	}
	if !ts[0].Finalized || ts[1].Finalized || ts[2].Finalized {
		t.Fatal("finalized must follow the transcript and mark only its last run")
	}
}

func TestFinalizedTranscriptAfterSpeechResumedIsNotFinalized(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)
	speechTurn(t, r)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	s.Transcript(Transcript{Text: "first half", Final: true, Finalized: true})
	fs := r.down.waitFor(t, "transcript", atLeast[*frames.TranscriptionFrame](1))
	if f := ofType[*frames.TranscriptionFrame](fs)[0]; f.Finalized {
		t.Fatalf("finalize confirmation that arrived after the user resumed speaking still marked the transcript Finalized=%v (upstream drops the pending finalize on VAD start)", f.Finalized)
	}
}

func TestSecondFinalizeConfirmationIsNotFinalizedAgain(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)
	speechTurn(t, r)
	s.Transcript(Transcript{Text: "one", Final: true, Finalized: true})
	s.Transcript(Transcript{Text: "two", Final: true, Finalized: true})
	fs := r.down.waitFor(t, "transcripts", atLeast[*frames.TranscriptionFrame](2))
	n := 0
	for _, f := range ofType[*frames.TranscriptionFrame](fs) {
		if f.Finalized {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("one finalize request produced %d finalized transcripts", n)
	}
}

type skippedFinalizeStream struct {
	*fakeStream
}

func (s *skippedFinalizeStream) Finalize() bool { return false }

func TestSkippedFinalizeDoesNotStripNextTurnFinalized(t *testing.T) {
	p := &skippedFinalizeStream{fakeStream: newFakeStream()}
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)

	speechTurn(t, r)
	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	s.Transcript(Transcript{Text: "hello world", Final: true, Finalized: true})

	fs := r.down.waitFor(t, "transcript", atLeast[*frames.TranscriptionFrame](1))
	if !ofType[*frames.TranscriptionFrame](fs)[0].Finalized {
		t.Fatal("finalized transcript stripped as the answer to a finalize that was never sent")
	}
}

func TestFinalizeAfterFinalizedClauseIsConfirmed(t *testing.T) {
	p := newFakeStream()
	r := newRig(t, NewStreaming("stt", p, Options{}), nil)
	s := p.getSink(t)

	r.send(frames.NewVADUserStartedSpeakingFrame(0.2))
	r.systemBarrier(t)
	s.Transcript(Transcript{Text: "first clause", Final: true, Finalized: true})
	r.down.waitFor(t, "first clause", atLeast[*frames.TranscriptionFrame](1))
	r.send(frames.NewVADUserStoppedSpeakingFrame(0))
	r.systemBarrier(t)
	s.Transcript(Transcript{Text: "second clause", Final: true})
	s.Transcript(Transcript{Final: true, Finalized: true})
	r.dataBarrier(t)

	if n := len(ofType[*frames.TranscriptionFinalizedFrame](r.down.snapshot())); n != 1 {
		t.Fatalf("finalized frames = %d, want 1", n)
	}
}
