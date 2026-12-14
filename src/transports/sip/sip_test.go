package sip

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/pem"
	"errors"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/emiago/sipgo"
	"github.com/emiago/sipgo/sip"
	"github.com/pion/rtp"
	"github.com/square-key-labs/strawgo-ai/src/audio/g711"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/pipeline"
	"github.com/square-key-labs/strawgo-ai/src/processors"
)

type tap struct {
	p      *processors.BaseProcessor
	mu     sync.Mutex
	frames []frames.Frame
}

func (h *tap) HandleFrame(ctx context.Context, f frames.Frame, dir frames.FrameDirection) error {
	h.mu.Lock()
	h.frames = append(h.frames, f)
	h.mu.Unlock()
	return h.p.PushFrame(f, dir)
}

func (h *tap) snapshot() []frames.Frame {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]frames.Frame(nil), h.frames...)
}

func (h *tap) waitFor(t *testing.T, what string, cond func([]frames.Frame) bool) []frames.Frame {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		fs := h.snapshot()
		if cond(fs) {
			return fs
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func count[T frames.Frame](fs []frames.Frame) int {
	n := 0
	for _, f := range fs {
		if _, ok := f.(T); ok {
			n++
		}
	}
	return n
}

type botCall struct {
	call *Call
	tap  *tap
	task *pipeline.PipelineTask
	done chan struct{}
	err  error
}

func runPipeline(c *Call) *botCall {
	tp := &tap{}
	tp.p = processors.NewBaseProcessor("tap", tp)
	task := pipeline.NewPipelineTask(pipeline.NewPipeline([]processors.FrameProcessor{c.Input(), tp.p, c.Output()}))
	b := &botCall{call: c, tap: tp, task: task, done: make(chan struct{})}
	go func() {
		b.err = task.Run(context.Background())
		close(b.done)
	}()
	return b
}

func (b *botCall) wait() error {
	<-b.done
	return b.err
}

func (b *botCall) waitDone(t *testing.T) {
	t.Helper()
	select {
	case <-b.done:
	case <-time.After(5 * time.Second):
		t.Fatal("pipeline did not finish")
	}
}

func startBot(t *testing.T, cfg Config) (*Endpoint, chan *botCall) {
	t.Helper()
	calls := make(chan *botCall, 4)
	cfg.Host = "127.0.0.1"
	cfg.Logger = quietLog
	if cfg.Params.HangupTimeout == 0 {
		cfg.Params.HangupTimeout = 500 * time.Millisecond
	}
	if cfg.Params.AudioInSampleRate == 0 {
		cfg.Params.AudioInSampleRate = 16000
	}
	if cfg.Handler == nil {
		cfg.Handler = func(ctx context.Context, c *Call) error {
			b := runPipeline(c)
			calls <- b
			return b.wait()
		}
	}
	ep, err := NewEndpoint(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := ep.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ep.Close() })
	return ep, calls
}

func nextCall(t *testing.T, calls chan *botCall) *botCall {
	t.Helper()
	select {
	case b := <-calls:
		b.tap.waitFor(t, "ClientConnectedFrame", func(fs []frames.Frame) bool { return count[*frames.ClientConnectedFrame](fs) == 1 })
		return b
	case <-time.After(5 * time.Second):
		t.Fatal("bot received no call")
	}
	return nil
}

func dialBot(t *testing.T, p *peer, ep *Endpoint, codecs []codec) *peerCall {
	t.Helper()
	pc, err := p.dial(t, "sip:bot@"+ep.Addr(), false, codecs)
	if err != nil {
		t.Fatal(err)
	}
	return pc
}

func loudPackets(pkts []rtp.Packet, pt uint8) int {
	n := 0
	for _, p := range pkts {
		if p.PayloadType == pt && rms(decodePayload(pt, p.Payload)) > 1000 {
			n++
		}
	}
	return n
}

func collect(c *peerCall, d time.Duration) []rtp.Packet {
	var out []rtp.Packet
	deadline := time.After(d)
	for {
		select {
		case p := <-c.recv:
			out = append(out, p)
		case <-deadline:
			return out
		}
	}
}

func drain(c *peerCall) {
	for {
		select {
		case <-c.recv:
		default:
			return
		}
	}
}

func speak(t *testing.T, b *botCall, d time.Duration, rate int) {
	t.Helper()
	n := int(d.Seconds() * float64(rate))
	if err := b.task.QueueFrame(frames.NewTTSAudioFrame(sine(n, 440, 8000, rate, 0), rate, 1)); err != nil {
		t.Fatal(err)
	}
}

func TestInboundCallAudioBothWaysAndRemoteHangup(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	if b.call.Direction() != Inbound || b.call.MediaEncrypted() {
		t.Fatalf("direction %v encrypted %v", b.call.Direction(), b.call.MediaEncrypted())
	}
	go pc.sendTone(15, 440)
	fs := b.tap.waitFor(t, "inbound audio", func(fs []frames.Frame) bool { return count[*frames.AudioFrame](fs) >= 5 })
	var loud bool
	for _, f := range fs {
		if a, ok := f.(*frames.AudioFrame); ok {
			if a.SampleRate != 16000 {
				t.Fatalf("audio at %d Hz, want 16000", a.SampleRate)
			}
			loud = loud || rms(a.Data) > 1000
		}
	}
	if !loud {
		t.Fatal("inbound audio decoded to silence")
	}
	drain(pc)
	speak(t, b, 400*time.Millisecond, 24000)
	if n := loudPackets(collect(pc, 700*time.Millisecond), 0); n < 10 {
		t.Fatalf("peer heard %d loud PCMU packets, want >= 10", n)
	}
	b.tap.waitFor(t, "bot speaking frames", func(fs []frames.Frame) bool {
		return count[*frames.BotStartedSpeakingFrame](fs) >= 1 && count[*frames.BotStoppedSpeakingFrame](fs) >= 0
	})
	pc.bye()
	b.tap.waitFor(t, "ClientDisconnectedFrame", func(fs []frames.Frame) bool { return count[*frames.ClientDisconnectedFrame](fs) == 1 })
	b.waitDone(t)
	if r := b.call.CloseReason(); r != RemoteHangup {
		t.Fatalf("close reason %q", r)
	}
}

func TestOutboundCallPCMAAndHangupHeadersOnEndFrame(t *testing.T) {
	ep, _ := startBot(t, Config{})
	p := newUDPPeer(t)
	p.set(func(o *peerOpts) { o.answerCodecs = []codec{{codecPCMA, 8}, {codecTelEvent, 101}} })
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	c, err := ep.Dial(ctx, "sip:peer@"+p.addr, DialOptions{Headers: map[string]string{"X-Campaign": "spring"}})
	if err != nil {
		t.Fatal(err)
	}
	inv := p.expect(sip.INVITE)
	if h := inv.GetHeader("X-Campaign"); h == nil || h.Value() != "spring" {
		t.Fatalf("INVITE header X-Campaign = %v", h)
	}
	pc := <-p.incoming
	b := runPipeline(c)
	b.tap.waitFor(t, "ClientConnectedFrame", func(fs []frames.Frame) bool { return count[*frames.ClientConnectedFrame](fs) == 1 })
	go pc.sendTone(15, 440)
	b.tap.waitFor(t, "loud A-law audio", func(fs []frames.Frame) bool {
		for _, f := range fs {
			if a, ok := f.(*frames.AudioFrame); ok && rms(a.Data) > 1000 {
				return true
			}
		}
		return false
	})
	drain(pc)
	speak(t, b, 300*time.Millisecond, 8000)
	if n := loudPackets(collect(pc, 600*time.Millisecond), 8); n < 8 {
		t.Fatalf("peer heard %d loud PCMA packets", n)
	}
	if err := c.SetHangupHeaders(map[string]string{"X-RouteType": "queue", "X-RouteValue": "billing"}); err != nil {
		t.Fatal(err)
	}
	if err := c.SetHangupHeaders(map[string]string{"Bad\r\nName": "x"}); !errors.Is(err, ErrBadHeader) {
		t.Fatalf("bad header accepted: %v", err)
	}
	if err := b.task.QueueFrame(frames.NewEndFrame()); err != nil {
		t.Fatal(err)
	}
	bye := p.expect(sip.BYE)
	if h := bye.GetHeader("X-RouteType"); h == nil || h.Value() != "queue" {
		t.Fatalf("BYE X-RouteType = %v", h)
	}
	if h := bye.GetHeader("X-RouteValue"); h == nil || h.Value() != "billing" {
		t.Fatalf("BYE X-RouteValue = %v", h)
	}
	b.waitDone(t)
	if r := c.CloseReason(); r != LocalHangup {
		t.Fatalf("close reason %q", r)
	}
}

func TestDTMFBothWays(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	pc.sendDigit(1)
	pc.sendDigit(11)
	pc.sendDigit(10)
	fs := b.tap.waitFor(t, "three DTMF frames", func(fs []frames.Frame) bool { return count[*frames.InputDTMFFrame](fs) >= 3 })
	var got []string
	for _, f := range fs {
		if d, ok := f.(*frames.InputDTMFFrame); ok {
			got = append(got, string(d.Button))
		}
	}
	if strings.Join(got, "") != "1#*" {
		t.Fatalf("DTMF in = %v", got)
	}
	drain(pc)
	urgent, _ := frames.NewOutputDTMFUrgentFrameFromString("4")
	queued, _ := frames.NewOutputDTMFFrameFromString("2#")
	if err := b.task.QueueFrames([]frames.Frame{urgent, queued}); err != nil {
		t.Fatal(err)
	}
	var events []byte
	seen := map[uint32]bool{}
	ends := 0
	for _, pkt := range collect(pc, 1200*time.Millisecond) {
		if pkt.PayloadType != 101 || len(pkt.Payload) < 4 {
			continue
		}
		if pkt.Payload[1]&0x80 != 0 {
			ends++
		}
		if !seen[pkt.Timestamp] {
			seen[pkt.Timestamp] = true
			events = append(events, pkt.Payload[0])
		}
	}
	slices.Sort(events)
	if !slices.Equal(events, []byte{2, 4, 11}) {
		t.Fatalf("DTMF out events = %v", events)
	}
	if ends != 3*dtmfEndRepeats {
		t.Fatalf("end packets = %d", ends)
	}
}

func TestManualAnswerAndReject(t *testing.T) {
	t.Run("reject", func(t *testing.T) {
		ep, _ := startBot(t, Config{ManualAnswer: true, Handler: func(ctx context.Context, c *Call) error {
			if c.Header("X-Tenant") != "acme" {
				t.Errorf("X-Tenant = %q", c.Header("X-Tenant"))
			}
			return c.Reject(503, "Overloaded", map[string]string{"Retry-After": "30"})
		}})
		p := newUDPPeer(t)
		_, err := p.dial(t, "sip:bot@"+ep.Addr(), false, localCodecs, sip.NewHeader("X-Tenant", "acme"))
		var res *sipgo.ErrDialogResponse
		if !errors.As(err, &res) {
			t.Fatalf("dial error %v", err)
		}
		if res.Res.StatusCode != 503 || res.Res.Reason != "Overloaded" {
			t.Fatalf("got %d %q", res.Res.StatusCode, res.Res.Reason)
		}
		if h := res.Res.GetHeader("Retry-After"); h == nil || h.Value() != "30" {
			t.Fatalf("Retry-After = %v", h)
		}
	})
	t.Run("answer", func(t *testing.T) {
		calls := make(chan *botCall, 1)
		ep, _ := startBot(t, Config{ManualAnswer: true, Handler: func(ctx context.Context, c *Call) error {
			if err := c.Reject(200, "", nil); !errors.Is(err, ErrBadStatus) {
				t.Errorf("reject 200: %v", err)
			}
			if err := c.Answer(); err != nil {
				return err
			}
			if err := c.Answer(); !errors.Is(err, ErrNotRinging) {
				t.Errorf("second answer: %v", err)
			}
			b := runPipeline(c)
			calls <- b
			return b.wait()
		}})
		p := newUDPPeer(t)
		pc := dialBot(t, p, ep, localCodecs)
		b := nextCall(t, calls)
		pc.bye()
		b.waitDone(t)
	})
}

func TestBlindTransferFrame(t *testing.T) {
	for _, tc := range []struct {
		name   string
		notify int
		ok     bool
	}{{"accepted", 200, true}, {"refused", 486, false}} {
		t.Run(tc.name, func(t *testing.T) {
			ep, calls := startBot(t, Config{})
			p := newUDPPeer(t)
			p.set(func(o *peerOpts) { o.referNotify = tc.notify })
			dialBot(t, p, ep, localCodecs)
			b := nextCall(t, calls)
			if err := b.call.SetTransferHeaders(map[string]string{"User-to-User": "56a390f3d2b7310023a2;encoding=hex"}); err != nil {
				t.Fatal(err)
			}
			result := make(chan error, 1)
			f := frames.NewTransferCallFrame("sip:agent@pbx.example.com")
			f.OnComplete = func(err error) { result <- err }
			if err := b.task.QueueFrame(f); err != nil {
				t.Fatal(err)
			}
			refer := p.expect(sip.REFER)
			if h := refer.GetHeader("Refer-To"); h == nil || h.Value() != "<sip:agent@pbx.example.com>" {
				t.Fatalf("Refer-To = %v", h)
			}
			if h := refer.GetHeader("User-to-User"); h == nil || h.Value() != "56a390f3d2b7310023a2;encoding=hex" {
				t.Fatalf("User-to-User = %v", h)
			}
			var err error
			select {
			case err = <-result:
			case <-time.After(5 * time.Second):
				t.Fatal("transfer did not complete")
			}
			if (err == nil) != tc.ok {
				t.Fatalf("transfer error %v", err)
			}
			b.tap.waitFor(t, "TransferCallResultFrame", func(fs []frames.Frame) bool {
				return count[*frames.TransferCallResultFrame](fs) == 1
			})
			if !tc.ok {
				if r := b.call.CloseReason(); r != "" {
					t.Fatalf("call closed after refused transfer: %q", r)
				}
				return
			}
			p.expect(sip.BYE)
			b.waitDone(t)
			if r := b.call.CloseReason(); r != TransferredReason {
				t.Fatalf("close reason %q", r)
			}
		})
	}
}

func TestRTPTimeoutDefault(t *testing.T) {
	if d := (Params{}).withDefaults().RTPTimeout; d != 30*time.Second {
		t.Fatalf("default RTPTimeout = %v, want 30s", d)
	}
	if d := (Params{RTPTimeout: -1}).withDefaults().RTPTimeout; d > 0 {
		t.Fatalf("negative RTPTimeout became %v", d)
	}
}

func TestRTPTimeoutClosesCall(t *testing.T) {
	ep, calls := startBot(t, Config{Params: Params{RTPTimeout: 600 * time.Millisecond}})
	p := newUDPPeer(t)
	dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	if err := b.call.SetHangupHeaders(map[string]string{"X-RouteType": "queue"}); err != nil {
		t.Fatal(err)
	}
	if h := p.expect(sip.BYE).GetHeader("X-RouteType"); h == nil || h.Value() != "queue" {
		t.Fatalf("rtp timeout BYE X-RouteType = %v", h)
	}
	b.tap.waitFor(t, "ClientDisconnectedFrame", func(fs []frames.Frame) bool { return count[*frames.ClientDisconnectedFrame](fs) == 1 })
	b.waitDone(t)
	if r := b.call.CloseReason(); r != RTPTimeoutReason {
		t.Fatalf("close reason %q", r)
	}
}

func TestRTCPKeepsCallAlive(t *testing.T) {
	ep, calls := startBot(t, Config{Params: Params{RTPTimeout: 300 * time.Millisecond}})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	rtcp := make([]byte, 28)
	rtcp[0], rtcp[1], rtcp[3] = 0x80, 200, 6
	for i := 0; i < 8; i++ {
		_, _ = pc.conn.WriteToUDP(rtcp, pc.remote)
		time.Sleep(100 * time.Millisecond)
	}
	if r := b.call.CloseReason(); r != "" {
		t.Fatalf("call closed while RTCP arrived: %q", r)
	}
	p.expect(sip.BYE)
	b.waitDone(t)
	if r := b.call.CloseReason(); r != RTPTimeoutReason {
		t.Fatalf("close reason %q", r)
	}
}

func TestRemoteByeReplyCarriesHangupHeaders(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	if err := b.call.SetHangupHeaders(map[string]string{"X-RouteValue": "billing"}); err != nil {
		t.Fatal(err)
	}
	res := pc.request(sip.BYE)
	if res.StatusCode != sip.StatusOK {
		t.Fatalf("BYE answered %d", res.StatusCode)
	}
	if h := res.GetHeader("X-RouteValue"); h == nil || h.Value() != "billing" {
		t.Fatalf("BYE reply X-RouteValue = %v", h)
	}
	b.waitDone(t)
	if r := b.call.CloseReason(); r != RemoteHangup {
		t.Fatalf("close reason %q", r)
	}
}

func TestInterruptionStopsQueuedAudio(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	drain(pc)
	speak(t, b, 3*time.Second, 8000)
	if n := loudPackets(collect(pc, 300*time.Millisecond), 0); n < 5 {
		t.Fatalf("bot not speaking: %d loud packets", n)
	}
	if err := b.task.QueueFrame(frames.NewInterruptionFrame()); err != nil {
		t.Fatal(err)
	}
	at := time.Now()
	var lateLoud, total int
	deadline := time.After(500 * time.Millisecond)
loop:
	for {
		select {
		case pkt := <-pc.recv:
			total++
			if time.Since(at) > 80*time.Millisecond && rms(decodePayload(0, pkt.Payload)) > 1000 {
				lateLoud++
			}
		case <-deadline:
			break loop
		}
	}
	if lateLoud != 0 {
		t.Fatalf("%d loud packets after the interruption", lateLoud)
	}
	if total < 15 {
		t.Fatalf("RTP stopped after interruption: %d packets", total)
	}
}

func TestReInviteCodecChangeKeepsAudio(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	speak(t, b, 3*time.Second, 8000)
	if n := loudPackets(collect(pc, 200*time.Millisecond), 0); n < 3 {
		t.Fatalf("no PCMU before re-INVITE: %d", n)
	}
	pcma := []codec{{codecPCMA, 8}, {codecTelEvent, 101}}
	req := sip.NewRequest(sip.INVITE, pc.target())
	req.SetTransport("UDP")
	req.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
	req.SetBody(buildSDP(net.IPv4(127, 0, 0, 1), pc.port(), 9, 2, pcma, nil))
	res := pc.do(req)
	if res.StatusCode != 200 {
		t.Fatalf("re-INVITE answered %d", res.StatusCode)
	}
	ans, err := parseSDP(res.Body())
	if err != nil || len(ans.codecs) == 0 || ans.codecs[0].name != codecPCMA {
		t.Fatalf("re-INVITE answer %+v %v", ans.codecs, err)
	}
	if err := pc.dc.WriteRequest(sip.NewRequest(sip.ACK, pc.target())); err != nil {
		t.Fatal(err)
	}
	pc.audio = codec{codecPCMA, 8}
	pkts := collect(pc, 400*time.Millisecond)
	if n := loudPackets(pkts, 8); n < 5 {
		t.Fatalf("bot audio did not continue on PCMA: %d loud packets of %d", n, len(pkts))
	}
	before := count[*frames.AudioFrame](b.tap.snapshot())
	go pc.sendTone(15, 440)
	b.tap.waitFor(t, "loud audio after codec change", func(fs []frames.Frame) bool {
		loud := 0
		for _, f := range fs[min(before, len(fs)):] {
			if a, ok := f.(*frames.AudioFrame); ok && rms(a.Data) > 1000 {
				loud++
			}
		}
		return loud >= 3
	})
}

func TestSIPInfoEvent(t *testing.T) {
	infos := make(chan Info, 1)
	ep, calls := startBot(t, Config{Params: Params{OnSIPInfo: func(c *Call, info Info) { infos <- info }}})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	nextCall(t, calls)
	req := sip.NewRequest(sip.INFO, pc.target())
	req.SetTransport("UDP")
	req.AppendHeader(sip.NewHeader("Content-Type", "application/json"))
	req.SetBody([]byte(`{"queue":"billing"}`))
	if res := pc.do(req); res.StatusCode != 200 {
		t.Fatalf("INFO answered %d", res.StatusCode)
	}
	select {
	case info := <-infos:
		if info.ContentType != "application/json" || string(info.Body) != `{"queue":"billing"}` {
			t.Fatalf("info %+v", info)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("no INFO event")
	}
}

func TestSRTP(t *testing.T) {
	t.Run("required and encrypted both ways with replay protection", func(t *testing.T) {
		ep, calls := startBot(t, Config{MediaEncryption: MediaEncryptionSRTP, Params: Params{DisableJitterBuffer: true}})
		p := newUDPPeer(t)
		pc, err := p.dial(t, "sip:bot@"+ep.Addr(), true, localCodecs)
		if err != nil {
			t.Fatal(err)
		}
		b := nextCall(t, calls)
		if !b.call.MediaEncrypted() {
			t.Fatal("call not encrypted")
		}
		drain(pc)
		speak(t, b, 300*time.Millisecond, 8000)
		if n := loudPackets(collect(pc, 600*time.Millisecond), 0); n < 8 {
			t.Fatalf("peer decrypted %d loud packets", n)
		}
		raw := pc.send(0, g711.PCM16ToUlaw(nil, sine(160, 440, 8000, 8000, 0)), 160, false)
		b.tap.waitFor(t, "decrypted audio", func(fs []frames.Frame) bool { return count[*frames.AudioFrame](fs) == 1 })
		_, _ = pc.conn.WriteToUDP(raw, pc.remote)
		time.Sleep(200 * time.Millisecond)
		if n := count[*frames.AudioFrame](b.tap.snapshot()); n != 1 {
			t.Fatalf("replayed SRTP packet delivered: %d frames", n)
		}
	})
	t.Run("plain offer refused when required", func(t *testing.T) {
		ep, _ := startBot(t, Config{MediaEncryption: MediaEncryptionSRTP})
		p := newUDPPeer(t)
		_, err := p.dial(t, "sip:bot@"+ep.Addr(), false, localCodecs)
		var res *sipgo.ErrDialogResponse
		if !errors.As(err, &res) || res.Res.StatusCode != 488 {
			t.Fatalf("dial error %v", err)
		}
	})
	t.Run("offer accepted when not required", func(t *testing.T) {
		ep, calls := startBot(t, Config{})
		p := newUDPPeer(t)
		if _, err := p.dial(t, "sip:bot@"+ep.Addr(), true, localCodecs); err != nil {
			t.Fatal(err)
		}
		if b := nextCall(t, calls); !b.call.MediaEncrypted() {
			t.Fatal("SRTP offer answered in the clear")
		}
	})
	t.Run("outbound refused when far end answers plain", func(t *testing.T) {
		ep, _ := startBot(t, Config{MediaEncryption: MediaEncryptionSRTP})
		p := newUDPPeer(t)
		p.set(func(o *peerOpts) { o.plainOnly = true })
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if _, err := ep.Dial(ctx, "sip:peer@"+p.addr, DialOptions{}); !errors.Is(err, ErrSRTPRequired) {
			t.Fatalf("dial error %v", err)
		}
		p.expect(sip.BYE)
	})
}

func TestAttendedTransfer(t *testing.T) {
	ep, calls := startBot(t, Config{})
	caller := newUDPPeer(t)
	agent := newUDPPeer(t)
	dialBot(t, caller, ep, localCodecs)
	b := nextCall(t, calls)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		done <- b.call.AttendedTransfer(ctx, "sip:agent@"+agent.addr, map[string]string{"X-Context": "vip"})
	}()
	inv := agent.expect(sip.INVITE)
	if h := inv.GetHeader("X-Context"); h == nil || h.Value() != "vip" {
		t.Fatalf("consult INVITE X-Context = %v", h)
	}
	refer := caller.expect(sip.REFER)
	referTo := refer.GetHeader("Refer-To").Value()
	consult := agent.call(inv)
	callID := inv.CallID().Value()
	fromTag, _ := inv.From().Params.Get("tag")
	toTag, _ := consult.ds.InviteResponse.To().Params.Get("tag")
	want := "Replaces=" + strings.NewReplacer("@", "%40", ";", "%3B", "=", "%3D").Replace(callID+";to-tag="+toTag+";from-tag="+fromTag)
	if !strings.HasPrefix(referTo, "<sip:agent@"+agent.addr+"?") || !strings.Contains(referTo, want) {
		t.Fatalf("Refer-To %q, want it to carry %q", referTo, want)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	caller.expect(sip.BYE)
	agent.expect(sip.BYE)
	b.waitDone(t)
	if r := b.call.CloseReason(); r != TransferredReason {
		t.Fatalf("close reason %q", r)
	}
}

func selfSignedCA(t *testing.T) (tls.Certificate, string) {
	t.Helper()
	caKey, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	caTmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "test CA"},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign,
	}
	caDER, err := x509.CreateCertificate(rand.Reader, caTmpl, caTmpl, &caKey.PublicKey, caKey)
	if err != nil {
		t.Fatal(err)
	}
	ca, _ := x509.ParseCertificate(caDER)
	key, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	leaf := &x509.Certificate{
		SerialNumber: big.NewInt(2), Subject: pkix.Name{CommonName: "registrar"},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		IPAddresses: []net.IP{net.IPv4(127, 0, 0, 1)}, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		KeyUsage: x509.KeyUsageDigitalSignature,
	}
	der, err := x509.CreateCertificate(rand.Reader, leaf, ca, &key.PublicKey, caKey)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "ca.pem")
	if err := os.WriteFile(path, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: caDER}), 0o600); err != nil {
		t.Fatal(err)
	}
	return tls.Certificate{Certificate: [][]byte{der}, PrivateKey: key}, path
}

func newRegistrar(t *testing.T, network string, cert tls.Certificate) *peer {
	t.Helper()
	var listener any
	var err error
	switch network {
	case "udp":
		listener, err = net.ListenPacket("udp", "127.0.0.1:0")
	case "tcp":
		listener, err = net.Listen("tcp", "127.0.0.1:0")
	case "tls":
		listener, err = tls.Listen("tcp", "127.0.0.1:0", &tls.Config{Certificates: []tls.Certificate{cert}, MinVersion: tls.VersionTLS12})
	}
	if err != nil {
		t.Fatal(err)
	}
	if c, ok := listener.(interface{ Close() error }); ok {
		t.Cleanup(func() { _ = c.Close() })
	}
	p := newPeer(t, network, listener)
	p.set(func(o *peerOpts) {
		o.realm = "example.test"
		o.users = map[string]string{"bot": "s3cret"}
		o.challengeInv = true
	})
	return p
}

func TestRegistrationDigestAndCallsThroughRegistrar(t *testing.T) {
	cert, caFile := selfSignedCA(t)
	for _, network := range []string{"udp", "tcp", "tls"} {
		t.Run(network, func(t *testing.T) {
			reg := newRegistrar(t, network, cert)
			calls := make(chan *botCall, 1)
			ep, err := NewEndpoint(Config{
				Transport: network, Host: "127.0.0.1", Logger: quietLog,
				Registration: &Registration{Registrar: reg.addr, Domain: "example.test", Username: "bot", Password: "s3cret", Expiry: time.Minute},
				TLS:          TLSConfig{CAFile: caFile},
				Params:       Params{AudioInSampleRate: 16000},
				Handler: func(ctx context.Context, c *Call) error {
					b := runPipeline(c)
					calls <- b
					return b.wait()
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			if err := ep.Start(context.Background()); err != nil {
				t.Fatal(err)
			}
			if !ep.Registered() {
				t.Fatal("not registered")
			}
			reg.expect(sip.REGISTER)
			binding := reg.binding("bot")
			if binding == "" || strings.Contains(binding, ":0;") {
				t.Fatalf("binding %q", binding)
			}

			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			out, err := ep.Dial(ctx, "alice", DialOptions{})
			if err != nil {
				t.Fatal(err)
			}
			inv := reg.expect(sip.INVITE)
			if inv.Recipient.User != "alice" || inv.Recipient.Host != "example.test" || inv.GetHeader("Authorization") == nil {
				t.Fatalf("INVITE %s auth=%v", inv.Recipient.String(), inv.GetHeader("Authorization"))
			}
			<-reg.incoming
			if err := out.Hangup(); err != nil {
				t.Fatal(err)
			}
			reg.expect(sip.BYE)

			reg.set(func(o *peerOpts) { o.challengeInv = false })
			if _, err := reg.dial(t, binding, false, localCodecs); err != nil {
				t.Fatalf("inbound call to the registered contact: %v", err)
			}
			nextCall(t, calls)

			if err := ep.Close(); err != nil {
				t.Fatal(err)
			}
			unreg := reg.expect(sip.REGISTER)
			if h := unreg.GetHeader("Expires"); h == nil || h.Value() != "0" {
				t.Fatalf("unregister Expires = %v", h)
			}
			if reg.binding("bot") != "" {
				t.Fatal("binding left at the registrar")
			}
		})
	}
	t.Run("tls rejects an untrusted registrar", func(t *testing.T) {
		reg := newRegistrar(t, "tls", cert)
		ep, err := NewEndpoint(Config{
			Transport: "tls", Host: "127.0.0.1", Logger: quietLog,
			Registration: &Registration{Registrar: reg.addr, Username: "bot", Password: "s3cret"},
		})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := ep.Start(ctx); err == nil {
			_ = ep.Close()
			t.Fatal("registered over TLS with an untrusted certificate")
		}
	})
	t.Run("wrong password fails", func(t *testing.T) {
		reg := newRegistrar(t, "udp", cert)
		ep, err := NewEndpoint(Config{Host: "127.0.0.1", Logger: quietLog,
			Registration: &Registration{Registrar: reg.addr, Username: "bot", Password: "nope"}})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := ep.Start(ctx); err == nil {
			_ = ep.Close()
			t.Fatal("registered with a wrong password")
		}
	})
}

func TestJitterBufferReordersAndHoldsMinimum(t *testing.T) {
	jb := newJitterBuffer(40*time.Millisecond, 60*time.Millisecond)
	t0 := time.Now()
	pkt := func(seq uint16) rtpPacket { return rtpPacket{seq: seq, ts: uint32(seq) * 160, ssrc: 1} }
	at := func(ms int) time.Time { return t0.Add(time.Duration(ms) * time.Millisecond) }
	jb.push(pkt(1), t0)
	if _, ok := jb.pop(at(39)); ok {
		t.Fatal("released before the minimum delay")
	}
	if p, ok := jb.pop(at(40)); !ok || p.seq != 1 {
		t.Fatalf("pop at 40ms = %v %v", p.seq, ok)
	}
	jb.push(pkt(3), at(41))
	jb.push(pkt(2), at(42))
	jb.push(pkt(2), at(43))
	for _, want := range []struct {
		ms  int
		seq uint16
	}{{60, 2}, {80, 3}} {
		if p, ok := jb.pop(at(want.ms)); !ok || p.seq != want.seq {
			t.Fatalf("pop at %dms = %v %v, want %d", want.ms, p.seq, ok, want.seq)
		}
	}
	if _, ok := jb.pop(at(200)); ok {
		t.Fatal("duplicate released")
	}
	jb.push(pkt(2), at(81))
	if _, ok := jb.nextDue(); ok {
		t.Fatal("late duplicate accepted")
	}
	jb.push(pkt(30), at(90))
	due, _ := jb.nextDue()
	if d := due.Sub(at(90)); d != 40*time.Millisecond {
		t.Fatalf("packet beyond the maximum scheduled %v ahead, want the minimum", d)
	}
}

func TestMain(m *testing.M) {
	sip.SetTimers(25*time.Millisecond, 400*time.Millisecond, 500*time.Millisecond)
	os.Exit(m.Run())
}

func reInvite(pc *peerCall, body []byte) *sip.Response {
	req := sip.NewRequest(sip.INVITE, pc.target())
	req.SetTransport("UDP")
	if body != nil {
		req.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
		req.SetBody(body)
	}
	return pc.do(req)
}

func ackPeer(pc *peerCall) {
	_ = pc.dc.WriteRequest(sip.NewRequest(sip.ACK, pc.target()))
}

func withDirection(sdp []byte, dir direction) []byte {
	return bytes.Replace(sdp, []byte("a=sendrecv"), []byte("a="+string(dir)), 1)
}

func TestHoldAnswerDirection(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	nextCall(t, calls)
	for dir, want := range map[direction]direction{dirSendOnly: dirRecvOnly, dirInactive: dirInactive, dirRecvOnly: dirSendOnly, dirSendRecv: dirSendRecv} {
		res := reInvite(pc, withDirection(buildSDP(net.IPv4(127, 0, 0, 1), pc.port(), 9, 2, localCodecs, nil), dir))
		ackPeer(pc)
		if !strings.Contains(string(res.Body()), "a="+string(want)+"\r\n") {
			t.Fatalf("a=%s re-INVITE answered %d without a=%s:\n%s", dir, res.StatusCode, want, res.Body())
		}
	}
}

func TestHoldStopsAudioSuspendsRTPTimeoutAndResumes(t *testing.T) {
	changes := make(chan MediaState, 8)
	ep, calls := startBot(t, Config{Params: Params{RTPTimeout: 500 * time.Millisecond, OnMediaChange: func(c *Call, st MediaState) { changes <- st }}})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	pc.sendTone(10, 440)
	res := reInvite(pc, withDirection(buildSDP(net.IPv4(127, 0, 0, 1), pc.port(), 9, 2, localCodecs, nil), dirInactive))
	ackPeer(pc)
	if res.StatusCode != 200 {
		t.Fatalf("hold answered %d", res.StatusCode)
	}
	if st := <-changes; !st.Held {
		t.Fatalf("hold event %+v", st)
	}
	time.Sleep(100 * time.Millisecond)
	drain(pc)
	speak(t, b, 1500*time.Millisecond, 8000)
	select {
	case <-b.call.Done():
		t.Fatalf("call on hold was hung up: %s", b.call.CloseReason())
	case <-time.After(1500 * time.Millisecond):
	}
	if n := len(collect(pc, 50*time.Millisecond)); n != 0 {
		t.Fatalf("bot sent %d RTP packets while held", n)
	}
	reInvite(pc, buildSDP(net.IPv4(127, 0, 0, 1), pc.port(), 9, 3, localCodecs, nil))
	ackPeer(pc)
	if st := <-changes; st.Held {
		t.Fatalf("resume event %+v", st)
	}
	speak(t, b, 300*time.Millisecond, 8000)
	if n := loudPackets(collect(pc, 600*time.Millisecond), 0); n < 8 {
		t.Fatalf("audio did not resume: %d loud packets", n)
	}
	p.expect(sip.BYE)
	if r := b.call.CloseReason(); r != RTPTimeoutReason {
		t.Fatalf("RTP timeout not restored after resume: close reason %q", r)
	}
}

func TestSRTPRequiredRefusesPlainReInvite(t *testing.T) {
	ep, calls := startBot(t, Config{MediaEncryption: MediaEncryptionSRTP})
	p := newUDPPeer(t)
	pc, err := p.dial(t, "sip:bot@"+ep.Addr(), true, localCodecs)
	if err != nil {
		t.Fatal(err)
	}
	b := nextCall(t, calls)
	plain, err := net.ListenUDP("udp", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	defer plain.Close()
	res := reInvite(pc, buildSDP(net.IPv4(127, 0, 0, 1), plain.LocalAddr().(*net.UDPAddr).Port, 9, 2, localCodecs, nil))
	ackPeer(pc)
	drain(pc)
	speak(t, b, 500*time.Millisecond, 8000)
	_ = plain.SetReadDeadline(time.Now().Add(time.Second))
	buf := make([]byte, 1500)
	clear := 0
	for {
		n, _, err := plain.ReadFromUDP(buf)
		if err != nil {
			break
		}
		var pkt rtp.Packet
		if pkt.Unmarshal(buf[:n]) == nil && len(pkt.Payload) == 160 && rms(decodePayload(0, pkt.Payload)) > 1000 {
			clear++
		}
	}
	if res.StatusCode != 488 || !b.call.MediaEncrypted() || clear > 0 {
		t.Fatalf("plain re-INVITE: status=%d MediaEncrypted=%v cleartext speech packets=%d", res.StatusCode, b.call.MediaEncrypted(), clear)
	}
	if n := loudPackets(collect(pc, 300*time.Millisecond), 0); n == 0 {
		t.Fatal("SRTP audio stopped after the refused re-INVITE")
	}
}

func TestOptionalSRTPDowngradeIsReported(t *testing.T) {
	changes := make(chan MediaState, 4)
	ep, calls := startBot(t, Config{Params: Params{OnMediaChange: func(c *Call, st MediaState) { changes <- st }}})
	p := newUDPPeer(t)
	pc, err := p.dial(t, "sip:bot@"+ep.Addr(), true, localCodecs)
	if err != nil {
		t.Fatal(err)
	}
	b := nextCall(t, calls)
	if res := reInvite(pc, buildSDP(net.IPv4(127, 0, 0, 1), pc.port(), 9, 2, localCodecs, nil)); res.StatusCode != 200 {
		t.Fatalf("status %d", res.StatusCode)
	}
	ackPeer(pc)
	select {
	case st := <-changes:
		if st.Encrypted || b.call.MediaEncrypted() {
			t.Fatalf("downgrade event %+v, MediaEncrypted=%v", st, b.call.MediaEncrypted())
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no event for the SRTP downgrade")
	}
}

func TestReInviteWithoutSDPAppliesAnswerInAck(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	res := reInvite(pc, nil)
	if res.StatusCode != 200 {
		t.Fatalf("status %d", res.StatusCode)
	}
	if _, err := parseSDP(res.Body()); err != nil {
		t.Fatalf("200 has no offer: %v", err)
	}
	moved, err := net.ListenUDP("udp", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	defer moved.Close()
	ack := sip.NewRequest(sip.ACK, pc.target())
	ack.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
	ack.SetBody(buildSDP(net.IPv4(127, 0, 0, 1), moved.LocalAddr().(*net.UDPAddr).Port, 9, 2, localCodecs, nil))
	if err := pc.dc.WriteRequest(ack); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	speak(t, b, 500*time.Millisecond, 8000)
	_ = moved.SetReadDeadline(time.Now().Add(time.Second))
	buf := make([]byte, 1500)
	got := 0
	for {
		if _, _, err := moved.ReadFromUDP(buf); err != nil {
			break
		}
		got++
	}
	if got == 0 {
		t.Fatal("SDP answer carried in ACK ignored")
	}
}

func TestRegistrationUsesGrantedContactExpiresAndReportsFailure(t *testing.T) {
	reg := newRegistrar(t, "udp", tls.Certificate{})
	reg.set(func(o *peerOpts) { o.grantExpires = "2" })
	events := make(chan error, 4)
	ep, err := NewEndpoint(Config{Host: "127.0.0.1", Logger: quietLog,
		Registration: &Registration{Registrar: reg.addr, Domain: "example.test", Username: "bot", Password: "s3cret", Expiry: 300 * time.Second,
			OnChange: func(ok bool, err error) {
				if !ok {
					events <- err
				}
			}}})
	if err != nil {
		t.Fatal(err)
	}
	if err := ep.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer ep.Close()
	reg.expect(sip.REGISTER)
	start := time.Now()
	reg.expect(sip.REGISTER)
	if d := time.Since(start); d > 2*time.Second {
		t.Fatalf("refresh after %v for a 2 s binding", d)
	}
	reg.set(func(o *peerOpts) { o.refuseReg = true })
	select {
	case err := <-events:
		if err == nil || ep.Registered() {
			t.Fatalf("failure event err=%v Registered=%v", err, ep.Registered())
		}
	case <-time.After(4 * time.Second):
		t.Fatal("no event after the registrar refused the refresh")
	}
}

func TestAnswerKeepsMediaLines(t *testing.T) {
	offer := "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n" +
		"m=video 4002 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n" +
		"m=audio 4000 RTP/AVP 0 101\r\na=rtpmap:0 PCMU/8000\r\na=rtpmap:101 telephone-event/8000\r\n"
	d, err := parseSDP([]byte(offer))
	if err != nil {
		t.Fatal(err)
	}
	m, err := newMediaSession(net.IPv4(127, 0, 0, 1), net.IPv4(127, 0, 0, 1))
	if err != nil {
		t.Fatal(err)
	}
	defer m.close()
	body, err := m.answer(d)
	if err != nil {
		t.Fatal(err)
	}
	var lines []string
	for _, l := range strings.Split(string(body), "\r\n") {
		if strings.HasPrefix(l, "m=") {
			lines = append(lines, l)
		}
	}
	if len(lines) != 2 || lines[0] != "m=video 0 RTP/AVP 96" || !strings.HasPrefix(lines[1], "m=audio ") {
		t.Fatalf("answer m-lines %q", lines)
	}
}

func TestAnswerProfileMatchesOffer(t *testing.T) {
	c, _ := newCrypto(1)
	offer := bytes.Replace(buildSDP(net.IPv4(127, 0, 0, 1), 4000, 1, 1, localCodecs, c), []byte("RTP/SAVP"), []byte("RTP/AVP"), 1)
	d, err := parseSDP(offer)
	if err != nil {
		t.Fatal(err)
	}
	m, _ := newMediaSession(net.IPv4(127, 0, 0, 1), net.IPv4(127, 0, 0, 1))
	defer m.close()
	body, err := m.answer(d)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(body), " RTP/AVP ") || strings.Contains(string(body), "a=crypto") || m.encrypted() {
		t.Fatalf("RTP/AVP offer with a=crypto answered:\n%s", body)
	}
	m.require = true
	if _, err := m.answer(d); !errors.Is(err, errPlainRequired) {
		t.Fatalf("SRTP-required endpoint accepted RTP/AVP with a=crypto: %v", err)
	}
}

func TestCryptoKeyParameters(t *testing.T) {
	c, _ := newCrypto(1)
	key := base64.StdEncoding.EncodeToString(c.key)
	for v, ok := range map[string]bool{
		"1 AES_CM_128_HMAC_SHA1_80 inline:" + key:                        true,
		"1 AES_CM_128_HMAC_SHA1_80 inline:" + key + "|2^31":              true,
		"1 AES_CM_128_HMAC_SHA1_80 inline:" + key + "|1048576":           true,
		"1 AES_CM_128_HMAC_SHA1_80 inline:" + key + "|2^20|1:4":          false,
		"1 AES_CM_128_HMAC_SHA1_80 inline:" + key + "|1:4":               false,
		"1 AES_CM_128_HMAC_SHA1_80 inline:" + key + " UNENCRYPTED_SRTCP": false,
	} {
		if got := parseCrypto(v) != nil; got != ok {
			t.Errorf("parseCrypto(%q) accepted=%v, want %v", v, got, ok)
		}
	}
	offer := strings.Replace(string(buildSDP(net.IPv4(127, 0, 0, 1), 4000, 1, 1, localCodecs, c)), key, key+"|2^20|1:4", 1)
	d, err := parseSDP([]byte(offer))
	if err != nil {
		t.Fatal(err)
	}
	m, _ := newMediaSession(net.IPv4(127, 0, 0, 1), net.IPv4(127, 0, 0, 1))
	defer m.close()
	if _, err := m.answer(d); !errors.Is(err, errNoCrypto) {
		t.Fatalf("SAVP offer whose only key needs an MKI: %v", err)
	}
}

func TestDTMFLateEndPacket(t *testing.T) {
	var det dtmfDetector
	n := 0
	for _, pkt := range []struct {
		ts uint32
		ev byte
	}{{1000, 1}, {1000, 1}, {2600, 2}, {1000, 1}, {2600, 2}} {
		if _, ok := det.detect(pkt.ts, dtmfPayload(nil, pkt.ev, true, 800)); ok {
			n++
		}
	}
	if n != 2 {
		t.Fatalf("2 key presses with a reordered end-packet retransmission produced %d digits", n)
	}
}

func TestCloseWhileAwaitingAck(t *testing.T) {
	ep, _ := startBot(t, Config{})
	p := newUDPPeer(t)
	var uri sip.Uri
	_ = sip.ParseUri("sip:bot@"+ep.Addr(), &uri)
	c := p.newRTP(sdpDesc{})
	defer c.conn.Close()
	req := sip.NewRequest(sip.INVITE, uri)
	req.SetTransport("UDP")
	req.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
	req.SetBody(buildSDP(net.IPv4(127, 0, 0, 1), c.port(), 9, 1, localCodecs, nil))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	dc, err := p.dua.WriteInvite(ctx, req)
	if err == nil {
		err = dc.WaitAnswer(ctx, sipgo.AnswerOptions{})
	}
	if err != nil {
		t.Fatal(err)
	}
	c.dc = dc
	p.mu.Lock()
	p.calls[req.CallID().Value()] = c
	p.mu.Unlock()
	_ = ep.Close()
	p.expect(sip.BYE)
}

func TestPacerBufferKeepsOrderAcrossCompaction(t *testing.T) {
	const chunk = 4
	mem := make([]byte, 4*chunk)
	p := &pacer{chunkBytes: chunk, buf: mem[:0], mem: mem}
	var want, got []byte
	next := byte(0)
	for _, n := range []int{3, 40, 2, 9, 1, 13, 5, 0, 7} {
		in := make([]byte, n)
		for i := range in {
			in[i] = next
			next++
		}
		want = append(want, in...)
		p.push(in)
		for len(p.buf) >= chunk {
			got = append(got, p.buf[:chunk]...)
			p.consume()
		}
	}
	got = append(got, p.buf...)
	if !bytes.Equal(got, want) {
		t.Fatalf("got %v\nwant %v", got, want)
	}
}

func TestCloseDuringFailedAnswerReturns(t *testing.T) {
	gotCall := make(chan *Call, 1)
	ep, _ := startBot(t, Config{
		ManualAnswer: true,
		Handler: func(ctx context.Context, c *Call) error {
			gotCall <- c
			<-c.Done()
			return nil
		},
	})
	p := newUDPPeer(t)
	for attempt := 0; attempt < 200; attempt++ {
		go func() { _, _ = p.dial(t, "sip:bot@"+ep.Addr(), false, []codec{{name: "G722", pt: 9}}) }()
		var c *Call
		select {
		case c = <-gotCall:
		case <-time.After(2 * time.Second):
			t.Fatalf("attempt %d: no inbound call", attempt)
		}
		answered := make(chan error, 1)
		closed := make(chan struct{})
		go func() { answered <- c.Answer() }()
		go func() { _ = c.Close(); close(closed) }()
		if err := <-answered; err == nil {
			t.Fatalf("attempt %d: answer with no shared codec succeeded", attempt)
		}
		select {
		case <-closed:
		case <-time.After(time.Second):
			t.Fatalf("attempt %d: Close hung after a failed answer", attempt)
		}
	}
}

func TestRemoteHangupBeforePipelineStartEndsTask(t *testing.T) {
	gotCall := make(chan *Call, 1)
	startPipe := make(chan struct{})
	pipeDone := make(chan error, 1)
	ep, _ := startBot(t, Config{
		Handler: func(ctx context.Context, c *Call) error {
			gotCall <- c
			<-startPipe
			err := pipeline.NewPipelineTask(pipeline.NewPipeline([]processors.FrameProcessor{c.Input(), c.Output()})).Run(ctx)
			pipeDone <- err
			return err
		},
	})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	c := <-gotCall
	pc.bye()
	select {
	case <-c.Done():
	case <-time.After(2 * time.Second):
		t.Fatal("call did not end after remote BYE")
	}
	close(startPipe)
	select {
	case <-pipeDone:
	case <-time.After(2 * time.Second):
		t.Fatal("pipeline task did not end when the call ended before StartFrame")
	}
}

func TestTransferFrameAfterEndCompletes(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	if err := b.task.QueueFrame(frames.NewEndFrame()); err != nil {
		t.Fatal(err)
	}
	b.waitDone(t)
	out := b.call.Output()
	<-out.senderDone
	for i := 0; i < 30; i++ {
		done := make(chan error, 1)
		f := frames.NewTransferCallFrame("sip:agent@127.0.0.1")
		f.OnComplete = func(err error) { done <- err }
		out.enqueue(context.Background(), outItem{kind: itemFrame, frame: f})
		select {
		case err := <-done:
			if err == nil {
				t.Fatalf("iteration %d: transfer after end succeeded", i)
			}
		case <-time.After(time.Second):
			t.Fatalf("iteration %d: transfer frame never completed", i)
		}
	}
}

func TestInterruptKeepsLiveTurnAudio(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	pc := newPacer(b.call.Output())
	live := sine(chunkSamples*4, 440, 8000, wireRate, 0)
	pc.accept(outItem{kind: itemAudio, pcm: live, ctx: context.Background()})
	pc.onInterrupt()
	if len(pc.buf) != len(live) {
		t.Fatalf("buffer after interruption = %d bytes, want %d", len(pc.buf), len(live))
	}
	dead, cancel := context.WithCancel(context.Background())
	pc.accept(outItem{kind: itemAudio, pcm: live, ctx: dead})
	cancel()
	pc.onInterrupt()
	if len(pc.buf) != 0 {
		t.Fatalf("interrupted audio kept: %d bytes", len(pc.buf))
	}
}

func TestOfferAfterSRTPDowngradeIsPlain(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc, err := p.dial(t, "sip:bot@"+ep.Addr(), true, localCodecs)
	if err != nil {
		t.Fatal(err)
	}
	b := nextCall(t, calls)
	plain := sip.NewRequest(sip.INVITE, pc.target())
	plain.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
	plain.SetBody(buildSDP(net.IPv4(127, 0, 0, 1), pc.port(), 2, 2, localCodecs, nil))
	if res := pc.do(plain); res == nil || res.StatusCode != 200 || b.call.MediaEncrypted() {
		t.Fatalf("downgrade re-INVITE: %v encrypted=%v", res, b.call.MediaEncrypted())
	}
	res := pc.do(sip.NewRequest(sip.INVITE, pc.target()))
	if res == nil || res.StatusCode != 200 {
		t.Fatalf("bodyless re-INVITE: %v", res)
	}
	offered, err := parseSDP(res.Body())
	if err != nil {
		t.Fatal(err)
	}
	if offered.secure || offered.crypto != nil {
		t.Fatalf("offer on a plain call = %s crypto=%v, want RTP/AVP without crypto", offered.proto, offered.crypto != nil)
	}
}

func TestSAVPAnswerWithoutUsableCryptoEndsCall(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc, err := p.dial(t, "sip:bot@"+ep.Addr(), true, localCodecs)
	if err != nil {
		t.Fatal(err)
	}
	b := nextCall(t, calls)
	re := sip.NewRequest(sip.INVITE, pc.target())
	if res := pc.do(re); res == nil || res.StatusCode != 200 {
		t.Fatalf("bodyless re-INVITE: %v", res)
	}
	answer := "v=0\r\no=- 1 3 IN IP4 127.0.0.1\r\ns=peer\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n" +
		"m=audio 5000 RTP/SAVP 0\r\na=rtpmap:0 PCMU/8000\r\n" +
		"a=crypto:1 AES_256_CM_HMAC_SHA1_80 inline:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\r\na=sendrecv\r\n"
	ack := sip.NewRequest(sip.ACK, pc.target())
	ack.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
	ack.AppendHeader(&sip.CSeqHeader{SeqNo: re.CSeq().SeqNo, MethodName: sip.ACK})
	ack.SetBody([]byte(answer))
	if err := pc.dc.WriteRequest(ack); err != nil {
		t.Fatal(err)
	}
	select {
	case <-b.call.Done():
	case <-time.After(2 * time.Second):
		t.Fatalf("call kept after an unusable RTP/SAVP answer (encrypted=%v)", b.call.MediaEncrypted())
	}
}

func TestOutboundFromUsesRegistrationDomain(t *testing.T) {
	cert, caFile := selfSignedCA(t)
	reg := newRegistrar(t, "udp", cert)
	ep, err := NewEndpoint(Config{
		Transport:    "udp",
		Host:         "127.0.0.1",
		ExternalHost: "203.0.113.10",
		User:         "local-ua",
		Logger:       quietLog,
		Registration: &Registration{Registrar: reg.addr, Domain: "example.test", Username: "bot", Password: "s3cret", Expiry: time.Minute},
		TLS:          TLSConfig{CAFile: caFile},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := ep.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer ep.Close()
	reg.expect(sip.REGISTER)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := ep.Dial(ctx, "alice", DialOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer out.Hangup()
	from := reg.expect(sip.INVITE).From().Address
	if from.User != "bot" || !strings.EqualFold(from.Host, "example.test") {
		t.Fatalf("From = %s, want sip:bot@example.test", from.String())
	}
}

func TestTransferNotifyThenByeReportsTransferred(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	p.set(func(o *peerOpts) { o.referNotify, o.referBye = 200, true })
	for i := 0; i < 5; i++ {
		dialBot(t, p, ep, localCodecs)
		b := nextCall(t, calls)
		if err := b.call.Transfer(context.Background(), "sip:agent@127.0.0.1", nil); err != nil {
			t.Fatalf("attempt %d: transfer: %v", i, err)
		}
		b.waitDone(t)
		if got := b.call.CloseReason(); got != TransferredReason {
			t.Fatalf("attempt %d: CloseReason = %q, want %q", i, got, TransferredReason)
		}
	}
}

func TestStaleByeRejectedAndCallKept(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	inv := pc.dc.InviteRequest
	bye := sip.NewRequest(sip.BYE, pc.target())
	bye.AppendHeader(sip.HeaderClone(inv.From()))
	bye.AppendHeader(sip.HeaderClone(pc.dc.InviteResponse.To()))
	bye.AppendHeader(sip.HeaderClone(inv.CallID()))
	bye.AppendHeader(&sip.CSeqHeader{SeqNo: inv.CSeq().SeqNo - 1, MethodName: sip.BYE})
	mf := sip.MaxForwardsHeader(70)
	bye.AppendHeader(&mf)
	bye.SetTransport("UDP")
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	res, err := p.dua.Client.Do(ctx, bye)
	if err != nil || res == nil || res.StatusCode != sip.StatusInternalServerError {
		t.Fatalf("stale BYE answered %v (err %v), want 500", res, err)
	}
	select {
	case <-b.call.Done():
		t.Fatal("stale BYE ended the call")
	default:
	}
}

func TestStaleAckKeepsPendingAnswer(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc := dialBot(t, p, ep, localCodecs)
	b := nextCall(t, calls)
	re := sip.NewRequest(sip.INVITE, pc.target())
	if res := pc.do(re); res == nil || res.StatusCode != 200 {
		t.Fatalf("bodyless re-INVITE: %v", res)
	}
	inv := pc.dc.InviteRequest
	stale := sip.NewRequest(sip.ACK, pc.target())
	stale.AppendHeader(sip.HeaderClone(inv.From()))
	stale.AppendHeader(sip.HeaderClone(pc.dc.InviteResponse.To()))
	stale.AppendHeader(sip.HeaderClone(inv.CallID()))
	stale.AppendHeader(&sip.CSeqHeader{SeqNo: inv.CSeq().SeqNo, MethodName: sip.ACK})
	mf := sip.MaxForwardsHeader(70)
	stale.AppendHeader(&mf)
	stale.SetTransport("UDP")
	if err := p.dua.Client.WriteRequest(stale); err != nil {
		t.Fatal(err)
	}
	ack := sip.NewRequest(sip.ACK, pc.target())
	ack.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
	ack.AppendHeader(&sip.CSeqHeader{SeqNo: re.CSeq().SeqNo, MethodName: sip.ACK})
	ack.SetBody(buildSDP(net.IPv4(127, 0, 0, 1), pc.port(), 2, 2, []codec{{codecPCMA, 8}}, nil))
	if err := pc.dc.WriteRequest(ack); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for b.call.MediaState().Codec != codecPCMA {
		if time.Now().After(deadline) {
			t.Fatalf("answer in the re-INVITE ACK dropped after a stale ACK; codec %q", b.call.MediaState().Codec)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestSRTPReupgradeUsesFreshKey(t *testing.T) {
	ep, calls := startBot(t, Config{})
	p := newUDPPeer(t)
	pc, err := p.dial(t, "sip:bot@"+ep.Addr(), true, localCodecs)
	if err != nil {
		t.Fatal(err)
	}
	b := nextCall(t, calls)
	first, err := parseSDP(pc.dc.InviteResponse.Body())
	if err != nil || first.crypto == nil {
		t.Fatalf("initial answer crypto: %v %v", first.crypto, err)
	}
	reinvite := func(crypto *sdpCrypto, version uint64) sdpDesc {
		req := sip.NewRequest(sip.INVITE, pc.target())
		req.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
		req.SetBody(buildSDP(net.IPv4(127, 0, 0, 1), pc.port(), 2, version, localCodecs, crypto))
		res := pc.do(req)
		if res == nil || res.StatusCode != 200 {
			t.Fatalf("re-INVITE: %v", res)
		}
		d, err := parseSDP(res.Body())
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	reinvite(nil, 2)
	if b.call.MediaEncrypted() {
		t.Fatal("call still encrypted after downgrade")
	}
	key, err := newCrypto(1)
	if err != nil {
		t.Fatal(err)
	}
	again := reinvite(key, 3)
	if again.crypto == nil || !b.call.MediaEncrypted() {
		t.Fatal("re-upgrade did not restore SRTP")
	}
	if bytes.Equal(again.crypto.key, first.crypto.key) {
		t.Fatal("re-upgrade reused the earlier SRTP key")
	}
}
