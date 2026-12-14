package sip

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/emiago/sipgo"
	"github.com/emiago/sipgo/sip"
	"github.com/pion/rtp"
	"github.com/square-key-labs/strawgo-ai/src/audio/g711"
	"github.com/square-key-labs/strawgo-ai/src/audio/resample"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/serializers"
)

type Direction int

const (
	Inbound Direction = iota
	Outbound
)

type callState int

const (
	stateRinging callState = iota
	stateAnswering
	stateAnswered
	stateEnded
)

var (
	ErrNotRinging = errors.New("sip: call is not ringing")
	ErrBadStatus  = errors.New("sip: reject status must be 300-699")
	ErrBadHeader  = errors.New("sip: header name or value cannot go on the wire")
)

type codecSet struct {
	send    codec
	recv    map[uint8]string
	dtmf    uint8
	hasDTMF bool
}

func newCodecSet(codecs []codec) *codecSet {
	cs := &codecSet{recv: make(map[uint8]string, len(codecs))}
	for _, c := range codecs {
		if c.name == codecTelEvent {
			cs.dtmf, cs.hasDTMF = c.pt, true
			continue
		}
		if cs.send.name == "" {
			cs.send = c
		}
		cs.recv[c.pt] = c.name
	}
	return cs
}

type Call struct {
	ep     *Endpoint
	params Params
	dir    Direction
	log    *logger.Logger
	media  *mediaSession
	offer  sdpDesc

	server *sipgo.DialogServerSession
	client *sipgo.DialogClientSession
	sdlg   *sipgo.Dialog

	input  *InputProcessor
	output *OutputProcessor

	mu              sync.Mutex
	state           callState
	remoteTarget    *sip.Uri
	hangupHeaders   []sip.Header
	transferHeaders []sip.Header
	reason          string
	transferring    bool
	referOutcome    chan int
	awaitingAnswer  bool
	answerCSeq      uint32
	answerOK        bool
	mediaState      MediaState

	codecs atomic.Pointer[codecSet]

	startedCh     chan struct{}
	establishedCh chan struct{}
	answerDone    chan struct{}
	mediaCh       chan struct{}
	done          chan struct{}
	endOnce       sync.Once
	disconnOnce   sync.Once
}

func newCall(e *Endpoint, dir Direction, server *sipgo.DialogServerSession, client *sipgo.DialogClientSession) (*Call, error) {
	m, err := newMediaSession(e.bindIP, e.mediaIP)
	if err != nil {
		return nil, err
	}
	m.require = e.cfg.MediaEncryption == MediaEncryptionSRTP
	c := &Call{
		ep:            e,
		params:        e.params,
		dir:           dir,
		log:           logger.WithPrefix("SIPCall"),
		media:         m,
		startedCh:     make(chan struct{}),
		establishedCh: make(chan struct{}),
		answerDone:    make(chan struct{}),
		mediaCh:       make(chan struct{}, 1),
		done:          make(chan struct{}),
	}
	c.codecs.Store(newCodecSet(nil))
	c.input = newInputProcessor(c)
	c.output = newOutputProcessor(c)
	if server != nil {
		c.server, c.sdlg = server, &server.Dialog
		go c.watchDialog()
	}
	go c.lifecycle()
	return c, nil
}

func (c *Call) attachClient(dc *sipgo.DialogClientSession) {
	c.client, c.sdlg = dc, &dc.Dialog
	go c.watchDialog()
}

func (c *Call) Input() *InputProcessor { return c.input }

func (c *Call) Output() *OutputProcessor { return c.output }

func (c *Call) Direction() Direction { return c.dir }

func (c *Call) Done() <-chan struct{} { return c.done }

func (c *Call) CallID() string {
	if c.sdlg == nil {
		return ""
	}
	if h := c.sdlg.InviteRequest.CallID(); h != nil {
		return h.Value()
	}
	return ""
}

func (c *Call) From() string { return c.sdlg.InviteRequest.From().Address.String() }

func (c *Call) To() string { return c.sdlg.InviteRequest.To().Address.String() }

func (c *Call) Header(name string) string {
	msg := c.sdlg.InviteRequest.GetHeader(name)
	if c.dir == Outbound && c.sdlg.InviteResponse != nil {
		msg = c.sdlg.InviteResponse.GetHeader(name)
	}
	if msg == nil {
		return ""
	}
	return msg.Value()
}

func (c *Call) MediaEncrypted() bool { return c.media.encrypted() }

func (c *Call) MediaState() MediaState {
	return MediaState{
		Codec:     c.codecs.Load().send.name,
		Encrypted: c.media.encrypted(),
		Held:      c.media.remoteDirection() != dirSendRecv,
	}
}

func (c *Call) mediaUpdated() {
	c.refreshCodecs()
	st := c.MediaState()
	c.mu.Lock()
	changed := st != c.mediaState
	c.mediaState = st
	c.mu.Unlock()
	select {
	case c.mediaCh <- struct{}{}:
	default:
	}
	if cb := c.params.OnMediaChange; changed && cb != nil {
		cb(c, st)
	}
}

func (c *Call) CloseReason() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.reason
}

func (c *Call) setReason(reason string) {
	c.mu.Lock()
	if c.reason == "" {
		c.reason = reason
	}
	c.mu.Unlock()
}

func (c *Call) setAnswered() {
	c.mu.Lock()
	if c.state != stateEnded {
		c.state = stateAnswered
	}
	c.mu.Unlock()
}

func (c *Call) Answer() error {
	if c.server == nil {
		return ErrNotRinging
	}
	c.mu.Lock()
	if c.state != stateRinging {
		c.mu.Unlock()
		return ErrNotRinging
	}
	c.state = stateAnswering
	c.mu.Unlock()
	body, err := c.media.answer(c.offer)
	if err != nil {
		c.mu.Lock()
		c.state = stateEnded
		c.mu.Unlock()
		_ = c.server.Respond(488, "Not Acceptable Here", nil)
		close(c.answerDone)
		c.end("rejected 488")
		return err
	}
	err = c.server.RespondSDP(body)
	c.mu.Lock()
	c.answerOK = err == nil || c.server.LoadState() >= sip.DialogStateEstablished
	ended := c.state == stateEnded
	if !ended && c.answerOK {
		c.state = stateAnswered
	}
	c.mu.Unlock()
	close(c.answerDone)
	if ended {
		return serializers.ErrCallEnded
	}
	if err != nil {
		_ = c.hangup("answer failed")
		return err
	}
	c.established()
	return nil
}

func (c *Call) Reject(status int, reason string, headers map[string]string) error {
	if status < 300 || status > 699 {
		return ErrBadStatus
	}
	hdrs, err := sipHeaders(headers)
	if err != nil {
		return err
	}
	if c.server == nil {
		return ErrNotRinging
	}
	c.mu.Lock()
	if c.state != stateRinging {
		c.mu.Unlock()
		return ErrNotRinging
	}
	c.state = stateEnded
	c.mu.Unlock()
	if reason == "" {
		reason = "Rejected"
	}
	err = c.server.Respond(status, reason, nil, hdrs...)
	c.end("rejected " + strconv.Itoa(status))
	return err
}

func (c *Call) SetHangupHeaders(headers map[string]string) error {
	hdrs, err := sipHeaders(headers)
	if err != nil {
		return err
	}
	c.mu.Lock()
	c.hangupHeaders = hdrs
	c.mu.Unlock()
	return nil
}

func (c *Call) SetTransferHeaders(headers map[string]string) error {
	hdrs, err := sipHeaders(headers)
	if err != nil {
		return err
	}
	c.mu.Lock()
	c.transferHeaders = hdrs
	c.mu.Unlock()
	return nil
}

func (c *Call) Hangup() error { return c.hangup(LocalHangup) }

func (c *Call) Close() error {
	c.mu.Lock()
	ringing := c.state == stateRinging && c.server != nil
	c.mu.Unlock()
	if ringing {
		if err := c.Reject(486, "Busy Here", nil); !errors.Is(err, ErrNotRinging) {
			return err
		}
	}
	return c.hangup(LocalHangup)
}

func (c *Call) hangup(reason string) error {
	c.mu.Lock()
	state := c.state
	if state == stateEnded {
		c.mu.Unlock()
		c.end(reason)
		return nil
	}
	if c.reason == "" {
		c.reason = reason
	}
	c.state = stateEnded
	headers := c.hangupHeaders
	c.mu.Unlock()
	if state == stateAnswering {
		<-c.answerDone
		c.mu.Lock()
		if c.answerOK {
			state = stateAnswered
		}
		c.mu.Unlock()
	}
	var err error
	if state == stateAnswered {
		ctx, cancel := context.WithTimeout(context.Background(), c.params.HangupTimeout)
		err = c.writeBye(ctx, headers)
		cancel()
	}
	c.end(reason)
	return err
}

func (c *Call) target() sip.Uri {
	c.mu.Lock()
	t := c.remoteTarget
	c.mu.Unlock()
	if t != nil {
		return *t.Clone()
	}
	if c.server != nil {
		if ct := c.server.InviteRequest.Contact(); ct != nil {
			return *ct.Address.Clone()
		}
		return *c.server.InviteRequest.From().Address.Clone()
	}
	if res := c.client.InviteResponse; res != nil {
		if ct := res.Contact(); ct != nil {
			return *ct.Address.Clone()
		}
	}
	return *c.client.InviteRequest.Recipient.Clone()
}

func (c *Call) do(ctx context.Context, req *sip.Request) (*sip.Response, error) {
	req.SetTransport(c.sdlg.InviteRequest.Transport())
	if c.server != nil {
		return c.server.Do(ctx, req)
	}
	return c.client.Do(ctx, req)
}

func (c *Call) writeBye(ctx context.Context, headers []sip.Header) error {
	bye := sip.NewRequest(sip.BYE, c.target())
	bye.SetTransport(c.sdlg.InviteRequest.Transport())
	for _, h := range headers {
		bye.AppendHeader(sip.HeaderClone(h))
	}
	if c.server != nil {
		return c.server.WriteBye(ctx, bye)
	}
	return c.client.WriteBye(ctx, bye)
}

func (c *Call) end(reason string) {
	c.endOnce.Do(func() {
		c.mu.Lock()
		if c.reason == "" {
			c.reason = reason
		}
		c.state = stateEnded
		c.mu.Unlock()
		c.log.Info("call %s ended: %s", c.CallID(), c.CloseReason())
		close(c.done)
		_ = c.media.close()
		if c.ep != nil && c.sdlg != nil {
			c.ep.untrack(c)
		}
	})
}

func (c *Call) watchDialog() {
	select {
	case <-c.sdlg.Context().Done():
		c.end(RemoteHangup)
	case <-c.done:
	}
}

func (c *Call) established() {
	c.refreshCodecs()
	c.mu.Lock()
	c.mediaState = MediaState{Codec: c.codecs.Load().send.name, Encrypted: c.media.encrypted(), Held: c.media.remoteDirection() != dirSendRecv}
	c.mu.Unlock()
	pkts := make(chan rtpPacket, 64)
	go c.readRTP(pkts)
	go c.playout(pkts)
	close(c.establishedCh)
}

func (c *Call) refreshCodecs() {
	cs := newCodecSet(c.media.negotiated())
	if prev := c.codecs.Swap(cs); prev.send.name != "" && prev.send != cs.send {
		c.log.Info("call %s audio codec now %s/%d", c.CallID(), cs.send.name, cs.send.pt)
	}
}

func (c *Call) onReInvite(req *sip.Request, tx sip.ServerTransaction) {
	if err := c.sdlg.ReadRequest(req, tx); err != nil {
		_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusInternalServerError, "Server Internal Error", nil))
		return
	}
	var body []byte
	var err error
	offered := len(req.Body()) == 0
	if offered {
		body, err = c.media.offer(c.media.encrypted() || c.media.require)
	} else {
		var desc sdpDesc
		if desc, err = parseSDP(req.Body()); err == nil {
			body, err = c.media.answer(desc)
		}
	}
	if err != nil {
		c.log.Warn("call %s re-INVITE: %v", c.CallID(), err)
		_ = tx.Respond(sip.NewResponseFromRequest(req, 488, "Not Acceptable Here", nil))
		return
	}
	c.mu.Lock()
	if ct := req.Contact(); ct != nil {
		c.remoteTarget = ct.Address.Clone()
	}
	c.awaitingAnswer = offered
	c.answerCSeq = req.CSeq().SeqNo
	c.mu.Unlock()
	res := sip.NewSDPResponseFromRequest(req, body)
	res.AppendHeader(c.ep.currentContact())
	_ = tx.Respond(res)
	if !offered {
		c.mediaUpdated()
	}
}

func (c *Call) onAck(req *sip.Request, tx sip.ServerTransaction) {
	if c.server != nil {
		_ = c.server.ReadAck(req, tx)
	}
	c.mu.Lock()
	pending := c.awaitingAnswer && req.CSeq().SeqNo == c.answerCSeq
	if pending {
		c.awaitingAnswer = false
	}
	c.mu.Unlock()
	if !pending || len(req.Body()) == 0 {
		return
	}
	desc, err := parseSDP(req.Body())
	if err == nil {
		err = c.media.applyAnswer(desc)
	}
	if err != nil {
		c.log.Warn("call %s answer in ACK: %v", c.CallID(), err)
		go func() { _ = c.hangup("media negotiation failed") }()
		return
	}
	c.mediaUpdated()
}

func (c *Call) readRTP(out chan<- rtpPacket) {
	defer close(out)
	buf := make([]byte, 1500)
	var pkt rtp.Packet
	for {
		err := c.media.read(buf, &pkt)
		if errors.Is(err, errSkipPacket) {
			continue
		}
		if errors.Is(err, errRTCPPacket) {
			select {
			case out <- rtpPacket{}:
			case <-c.done:
				return
			}
			continue
		}
		if err != nil {
			if errors.Is(err, net.ErrClosed) {
				return
			}
			select {
			case <-c.done:
				return
			default:
				continue
			}
		}
		if len(pkt.Payload) == 0 {
			continue
		}
		p := rtpPacket{seq: pkt.SequenceNumber, ts: pkt.Timestamp, ssrc: pkt.SSRC, pt: pkt.PayloadType, payload: append([]byte(nil), pkt.Payload...)}
		select {
		case out <- p:
		case <-c.done:
			return
		}
	}
}

func (c *Call) playout(in <-chan rtpPacket) {
	var jb *jitterBuffer
	if !c.params.DisableJitterBuffer {
		jb = newJitterBuffer(c.params.JitterBufferMin, c.params.JitterBufferMax)
	}
	timer := time.NewTimer(time.Hour)
	timer.Stop()
	defer timer.Stop()
	var rtpTimeout <-chan time.Time
	var rtpTimer *time.Timer
	if c.params.RTPTimeout > 0 {
		rtpTimer = time.NewTimer(c.params.RTPTimeout)
		defer rtpTimer.Stop()
		rtpTimeout = rtpTimer.C
	}
	var det dtmfDetector
	dec := &decoder{}
	for {
		select {
		case p, ok := <-in:
			if !ok {
				return
			}
			if rtpTimeout != nil {
				rtpTimer.Reset(c.params.RTPTimeout)
			}
			if p.payload == nil {
				continue
			}
			cs := c.codecs.Load()
			if cs.hasDTMF && p.pt == cs.dtmf {
				if k, ok := det.detect(p.ts, p.payload); ok {
					c.input.deliverDTMF(k)
				}
				continue
			}
			if jb == nil {
				c.deliver(dec, p)
				continue
			}
			jb.push(p, time.Now())
		case <-timer.C:
		case <-c.mediaCh:
			if rtpTimeout != nil {
				rtpTimer.Reset(c.params.RTPTimeout)
			}
		case <-rtpTimeout:
			if !c.media.remoteDirection().sends() {
				rtpTimer.Reset(c.params.RTPTimeout)
				continue
			}
			rtpTimeout = nil
			c.log.Warn("call %s: no audio for %v, closing", c.CallID(), c.params.RTPTimeout)
			go func() { _ = c.hangup(RTPTimeoutReason) }()
		case <-c.done:
			return
		}
		if jb == nil {
			continue
		}
		now := time.Now()
		for {
			p, ok := jb.pop(now)
			if !ok {
				break
			}
			c.deliver(dec, p)
		}
		if due, ok := jb.nextDue(); ok {
			timer.Reset(time.Until(due))
		}
	}
}

type decoder struct {
	pcm []byte
	rs  *resample.Resampler
}

func (c *Call) deliver(d *decoder, p rtpPacket) {
	name, ok := c.codecs.Load().recv[p.pt]
	if !ok || !c.input.started.Load() {
		return
	}
	if name == codecPCMA {
		d.pcm = g711.AlawToPCM16(d.pcm[:0], p.payload)
	} else {
		d.pcm = g711.UlawToPCM16(d.pcm[:0], p.payload)
	}
	target := c.input.targetRate()
	var data []byte
	if target == wireRate {
		data = append([]byte(nil), d.pcm...)
	} else {
		if d.rs == nil || d.rs.OutRate() != target {
			rs, err := resample.New(wireRate, target)
			if err != nil {
				c.log.Warn("input resampler: %v", err)
				return
			}
			d.rs = rs
		}
		data = d.rs.ProcessBytes(make([]byte, 0, 2*d.rs.MaxOutput(len(d.pcm)/2)), d.pcm)
	}
	c.input.deliverAudio(frames.NewAudioFrame(data, target, 1))
}

func (c *Call) lifecycle() {
	select {
	case <-c.startedCh:
	case <-c.done:
		return
	}
	select {
	case <-c.establishedCh:
	case <-c.done:
		c.disconnected()
		return
	}
	_ = c.input.PushFrame(frames.NewClientConnectedFrame(), frames.Downstream)
	if cb := c.params.OnClientConnected; cb != nil {
		cb(c)
	}
	<-c.done
	c.disconnected()
}

func (c *Call) disconnected() {
	c.disconnOnce.Do(c.notifyDisconnected)
}

func (c *Call) notifyDisconnected() {
	if c.input.ending.Load() {
		return
	}
	_ = c.input.PushFrame(frames.NewClientDisconnectedFrame(), frames.Downstream)
	if cb := c.params.OnClientDisconnected; cb != nil {
		cb(c)
		return
	}
	if reason := c.CloseReason(); reason == TransferredReason {
		_ = c.input.PushFrame(frames.NewEndTaskFrame("call transferred"), frames.Upstream)
	} else {
		_ = c.input.PushFrame(frames.NewCancelTaskFrame("sip call ended: "+reason), frames.Upstream)
	}
}

func (c *Call) onInfo(req *sip.Request) {
	cb := c.params.OnSIPInfo
	if cb == nil {
		return
	}
	info := Info{Body: append([]byte(nil), req.Body()...)}
	if ct := req.ContentType(); ct != nil {
		info.ContentType = ct.Value()
	}
	cb(c, info)
}

func (c *Call) onNotify(req *sip.Request) {
	frag := strings.TrimSpace(string(req.Body()))
	rest, ok := strings.CutPrefix(frag, "SIP/2.0 ")
	if !ok || len(rest) < 3 {
		return
	}
	code, err := strconv.Atoi(rest[:3])
	if err != nil || code < 200 {
		return
	}
	c.mu.Lock()
	ch := c.referOutcome
	if ch != nil && code < 300 && c.reason == "" {
		c.reason = TransferredReason
	}
	c.mu.Unlock()
	if ch != nil {
		select {
		case ch <- code:
		default:
		}
	}
}

func (c *Call) beginTransfer() (chan int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	switch {
	case c.state == stateEnded:
		return nil, serializers.ErrCallEnded
	case c.state != stateAnswered:
		return nil, serializers.ErrTransferUnsupported
	case c.transferring:
		return nil, serializers.ErrTransferInProgress
	}
	c.transferring = true
	c.referOutcome = make(chan int, 1)
	return c.referOutcome, nil
}

func (c *Call) endTransfer() {
	c.mu.Lock()
	c.transferring = false
	c.referOutcome = nil
	c.mu.Unlock()
}

func (c *Call) remoteHost() string {
	if c.dir == Inbound {
		return c.sdlg.InviteRequest.From().Address.Host
	}
	return c.sdlg.InviteRequest.Recipient.Host
}

func (c *Call) Transfer(ctx context.Context, target string, headers map[string]string) error {
	hdrs, err := sipHeaders(headers)
	if err != nil {
		return err
	}
	return c.transfer(ctx, target, hdrs)
}

func (c *Call) transfer(ctx context.Context, target string, hdrs []sip.Header) error {
	uri, err := c.ep.targetURI(target, c.remoteHost())
	if err != nil {
		return err
	}
	outcome, err := c.beginTransfer()
	if err != nil {
		return err
	}
	defer c.endTransfer()
	return c.referAndWait(ctx, "<"+uri.String()+">", hdrs, outcome)
}

func (c *Call) referAndWait(ctx context.Context, referTo string, hdrs []sip.Header, outcome <-chan int) error {
	req := sip.NewRequest(sip.REFER, c.target())
	req.AppendHeader(sip.NewHeader("Refer-To", referTo))
	req.AppendHeader(sip.NewHeader("Referred-By", "<"+c.ep.currentContact().Address.String()+">"))
	for _, h := range hdrs {
		req.AppendHeader(sip.HeaderClone(h))
	}
	res, err := c.do(ctx, req)
	if err != nil {
		return fmt.Errorf("%w: %w", serializers.ErrTransferOutcomeUnknown, err)
	}
	if res.StatusCode != sip.StatusAccepted && res.StatusCode != sip.StatusOK {
		return fmt.Errorf("sip: REFER refused with %d %s", res.StatusCode, res.Reason)
	}
	timer := time.NewTimer(c.params.TransferTimeout)
	defer timer.Stop()
	select {
	case code := <-outcome:
		return c.transferResult(code)
	case <-c.done:
		select {
		case code := <-outcome:
			return c.transferResult(code)
		default:
		}
		return fmt.Errorf("%w: the call ended before the transfer reported back", serializers.ErrTransferOutcomeUnknown)
	case <-timer.C:
		return fmt.Errorf("%w: no final NOTIFY within %v", serializers.ErrTransferOutcomeUnknown, c.params.TransferTimeout)
	case <-ctx.Done():
		return fmt.Errorf("%w: %w", serializers.ErrTransferOutcomeUnknown, ctx.Err())
	}
}

func (c *Call) transferResult(code int) error {
	if code >= 300 {
		return fmt.Errorf("sip: transfer target answered %d", code)
	}
	_ = c.hangup(TransferredReason)
	return nil
}

func (c *Call) AttendedTransfer(ctx context.Context, target string, headers map[string]string) error {
	outcome, err := c.beginTransfer()
	if err != nil {
		return err
	}
	defer c.endTransfer()
	consult, err := c.ep.Dial(ctx, target, DialOptions{Headers: headers})
	if err != nil {
		return fmt.Errorf("sip: consult call: %w", err)
	}
	inv, res := consult.sdlg.InviteRequest, consult.sdlg.InviteResponse
	fromTag, _ := inv.From().Params.Get("tag")
	toTag, _ := res.To().Params.Get("tag")
	replaces := url.QueryEscape(consult.CallID() + ";to-tag=" + toTag + ";from-tag=" + fromTag)
	referTo := sip.Uri{Scheme: inv.Recipient.Scheme, User: inv.Recipient.User, Host: inv.Recipient.Host, Port: inv.Recipient.Port}
	if err := c.referAndWait(ctx, "<"+referTo.String()+"?Replaces="+replaces+">", nil, outcome); err != nil {
		_ = consult.Hangup()
		return err
	}
	_ = consult.hangup(TransferredReason)
	return nil
}

func sipHeaders(headers map[string]string) ([]sip.Header, error) {
	names := make([]string, 0, len(headers))
	for name, value := range headers {
		if name == "" || strings.ContainsAny(name, "\r\n: \t") || strings.ContainsAny(value, "\r\n") {
			return nil, ErrBadHeader
		}
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]sip.Header, 0, len(names))
	for _, name := range names {
		out = append(out, sip.NewHeader(name, headers[name]))
	}
	return out, nil
}
