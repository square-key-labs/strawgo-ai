package sip

import (
	"context"
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"log/slog"
	"math"
	"net"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/emiago/sipgo"
	"github.com/emiago/sipgo/sip"
	"github.com/pion/rtp"
	"github.com/pion/srtp/v3"
	"github.com/square-key-labs/strawgo-ai/src/audio/g711"
)

var quietLog = slog.New(slog.DiscardHandler)

type peer struct {
	t       *testing.T
	network string
	ua      *sipgo.UserAgent
	srv     *sipgo.Server
	dua     *sipgo.DialogUA
	addr    string

	mu       sync.Mutex
	opts     peerOpts
	calls    map[string]*peerCall
	reqs     chan *sip.Request
	incoming chan *peerCall
	bindings map[string]string
}

type peerOpts struct {
	answerCodecs []codec
	referNotify  int
	referBye     bool
	realm        string
	users        map[string]string
	challengeInv bool
	plainOnly    bool
	grantExpires string
	refuseReg    bool
}

type peerCall struct {
	p      *peer
	ds     *sipgo.DialogServerSession
	dc     *sipgo.DialogClientSession
	conn   *net.UDPConn
	remote *net.UDPAddr
	audio  codec
	dtmf   uint8
	enc    *srtp.Context
	dec    *srtp.Context
	key    []byte
	recv   chan rtp.Packet
	seq    uint16
	ts     uint32
	offer  sdpDesc
}

func newPeer(t *testing.T, network string, listener any) *peer {
	t.Helper()
	ua, err := sipgo.NewUA(sipgo.WithUserAgent("peer"))
	if err != nil {
		t.Fatal(err)
	}
	srv, err := sipgo.NewServer(ua, sipgo.WithServerLogger(quietLog))
	if err != nil {
		t.Fatal(err)
	}
	p := &peer{
		t:        t,
		network:  network,
		ua:       ua,
		srv:      srv,
		opts:     peerOpts{answerCodecs: localCodecs, referNotify: 200},
		calls:    make(map[string]*peerCall),
		reqs:     make(chan *sip.Request, 64),
		incoming: make(chan *peerCall, 4),
		bindings: make(map[string]string),
	}
	var port int
	var serve func()
	switch l := listener.(type) {
	case net.PacketConn:
		port = l.LocalAddr().(*net.UDPAddr).Port
		serve = func() { _ = srv.ServeUDP(l) }
	case net.Listener:
		port = l.Addr().(*net.TCPAddr).Port
		if network == "tls" {
			serve = func() { _ = srv.ServeTLS(l) }
		} else {
			serve = func() { _ = srv.ServeTCP(l) }
		}
	}
	p.addr = net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	opts := []sipgo.ClientOption{sipgo.WithClientLogger(quietLog), sipgo.WithClientHostname("127.0.0.1")}
	if network == "udp" {
		opts = append(opts, sipgo.WithClientConnectionAddr(p.addr))
	}
	cli, err := sipgo.NewClient(ua, opts...)
	if err != nil {
		t.Fatal(err)
	}
	contact := sip.ContactHeader{Address: sip.Uri{Scheme: "sip", User: "peer", Host: "127.0.0.1", Port: port, UriParams: sip.NewParams(), Headers: sip.NewParams()}}
	contact.Address.UriParams.Add("transport", network)
	p.dua = &sipgo.DialogUA{Client: cli, ContactHDR: contact}
	srv.OnInvite(p.onInvite)
	srv.OnAck(func(req *sip.Request, tx sip.ServerTransaction) {
		if c := p.call(req); c != nil && c.ds != nil {
			_ = c.ds.ReadAck(req, tx)
		}
	})
	srv.OnBye(func(req *sip.Request, tx sip.ServerTransaction) {
		p.reqs <- req
		c := p.call(req)
		if c == nil {
			_ = tx.Respond(sip.NewResponseFromRequest(req, 481, "No Call", nil))
			return
		}
		if c.ds != nil {
			_ = c.ds.ReadBye(req, tx)
		} else {
			_ = c.dc.ReadBye(req, tx)
		}
	})
	srv.OnInfo(p.record(200))
	srv.OnNotify(p.record(200))
	srv.OnRefer(p.onRefer)
	srv.OnRegister(p.onRegister)
	go serve()
	if pc, ok := listener.(net.PacketConn); ok {
		awaitUDPListener(ua, pc.LocalAddr().String())
	}
	t.Cleanup(func() {
		p.mu.Lock()
		for _, c := range p.calls {
			_ = c.conn.Close()
		}
		p.mu.Unlock()
		_ = ua.Close()
	})
	return p
}

func newUDPPeer(t *testing.T) *peer {
	t.Helper()
	l, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = l.Close() })
	return newPeer(t, "udp", l)
}

func (p *peer) set(f func(*peerOpts)) {
	p.mu.Lock()
	defer p.mu.Unlock()
	f(&p.opts)
}

func (p *peer) options() peerOpts {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.opts
}

func (p *peer) record(status int) sipgo.RequestHandler {
	return func(req *sip.Request, tx sip.ServerTransaction) {
		p.reqs <- req
		_ = tx.Respond(sip.NewResponseFromRequest(req, status, "OK", nil))
	}
}

func (p *peer) call(req *sip.Request) *peerCall {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.calls[req.CallID().Value()]
}

func (p *peer) expect(method sip.RequestMethod) *sip.Request {
	p.t.Helper()
	deadline := time.After(5 * time.Second)
	for {
		select {
		case r := <-p.reqs:
			if r.Method == method {
				return r
			}
		case <-deadline:
			p.t.Fatalf("peer received no %s", method)
		}
	}
}

func (p *peer) newRTP(offer sdpDesc) *peerCall {
	conn, err := net.ListenUDP("udp", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		p.t.Fatal(err)
	}
	return &peerCall{p: p, conn: conn, recv: make(chan rtp.Packet, 4096), seq: 100, ts: 1000, offer: offer}
}

func (c *peerCall) port() int { return c.conn.LocalAddr().(*net.UDPAddr).Port }

func (c *peerCall) apply(d sdpDesc) {
	c.remote = &net.UDPAddr{IP: d.ip, Port: d.port}
	for _, cd := range d.codecs {
		switch {
		case cd.name == codecTelEvent:
			c.dtmf = cd.pt
		case c.audio.name == "":
			c.audio = cd
		}
	}
	if d.crypto != nil && c.key != nil {
		c.enc, _ = srtp.CreateContext(c.key[:16], c.key[16:], srtp.ProtectionProfileAes128CmHmacSha1_80)
		c.dec, _ = srtp.CreateContext(d.crypto.key[:16], d.crypto.key[16:], srtp.ProtectionProfileAes128CmHmacSha1_80)
	}
	go c.readLoop()
}

func (c *peerCall) readLoop() {
	buf := make([]byte, 1500)
	for {
		n, _, err := c.conn.ReadFromUDP(buf)
		if err != nil {
			return
		}
		data := buf[:n]
		if c.dec != nil {
			if data, err = c.dec.DecryptRTP(nil, data, nil); err != nil {
				continue
			}
		}
		var pkt rtp.Packet
		if pkt.Unmarshal(data) != nil {
			continue
		}
		pkt.Payload = append([]byte(nil), pkt.Payload...)
		select {
		case c.recv <- pkt:
		default:
		}
	}
}

func (c *peerCall) send(pt uint8, payload []byte, advance uint32, marker bool) []byte {
	pkt := rtp.Packet{Header: rtp.Header{Version: 2, PayloadType: pt, SequenceNumber: c.seq, Timestamp: c.ts, SSRC: 0x1234, Marker: marker}, Payload: payload}
	c.seq++
	c.ts += advance
	raw, err := pkt.Marshal()
	if err != nil {
		c.p.t.Fatal(err)
	}
	if c.enc != nil {
		if raw, err = c.enc.EncryptRTP(nil, raw, nil); err != nil {
			c.p.t.Fatal(err)
		}
	}
	_, _ = c.conn.WriteToUDP(raw, c.remote)
	return raw
}

func (c *peerCall) sendTone(n int, freq float64) {
	for i := 0; i < n; i++ {
		pcm := sine(160, freq, 8000, 8000, i*160)
		var payload []byte
		if c.audio.name == codecPCMA {
			payload = g711.PCM16ToAlaw(nil, pcm)
		} else {
			payload = g711.PCM16ToUlaw(nil, pcm)
		}
		c.send(c.audio.pt, payload, 160, i == 0)
		time.Sleep(20 * time.Millisecond)
	}
}

func (c *peerCall) sendDigit(ev byte) {
	for i := 0; i < 4; i++ {
		end := i == 3
		c.send(c.dtmf, dtmfPayload(nil, ev, end, uint16((i+1)*160)), 0, i == 0)
		time.Sleep(10 * time.Millisecond)
	}
	c.send(c.dtmf, dtmfPayload(nil, ev, true, 640), 640, false)
}

func (c *peerCall) dialog() interface {
	Do(context.Context, *sip.Request) (*sip.Response, error)
} {
	if c.ds != nil {
		return c.ds
	}
	return c.dc
}

func (c *peerCall) target() sip.Uri {
	if c.ds != nil {
		return c.ds.InviteRequest.Contact().Address
	}
	return c.dc.InviteResponse.Contact().Address
}

func (c *peerCall) request(method sip.RequestMethod, headers ...sip.Header) *sip.Response {
	c.p.t.Helper()
	req := sip.NewRequest(method, c.target())
	req.SetTransport(strings.ToUpper(c.p.network))
	for _, h := range headers {
		req.AppendHeader(h)
	}
	return c.do(req)
}

func (c *peerCall) do(req *sip.Request) *sip.Response {
	c.p.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	res, err := c.dialog().Do(ctx, req)
	if err != nil {
		c.p.t.Fatalf("%s: %v", req.Method, err)
	}
	return res
}

func (c *peerCall) bye() {
	c.p.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	var err error
	if c.ds != nil {
		err = c.ds.Bye(ctx)
	} else {
		err = c.dc.Bye(ctx)
	}
	if err != nil {
		c.p.t.Fatalf("bye: %v", err)
	}
}

func (p *peer) onInvite(req *sip.Request, tx sip.ServerTransaction) {
	o := p.options()
	if to := req.To(); to != nil && to.Params.Has("tag") {
		_ = tx.Respond(sip.NewResponseFromRequest(req, 488, "Not Here", nil))
		return
	}
	if o.challengeInv && !p.authorized(req) {
		res := sip.NewResponseFromRequest(req, sip.StatusUnauthorized, "Unauthorized", nil)
		res.AppendHeader(sip.NewHeader("WWW-Authenticate", `Digest realm="`+p.options().realm+`", nonce="n0nce", algorithm=MD5`))
		_ = tx.Respond(res)
		return
	}
	p.reqs <- req
	offer, err := parseSDP(req.Body())
	if err != nil {
		_ = tx.Respond(sip.NewResponseFromRequest(req, 488, "Bad SDP", nil))
		return
	}
	ds, err := p.dua.ReadInvite(req, tx)
	if err != nil {
		return
	}
	var codecs []codec
	for _, want := range o.answerCodecs {
		for _, o := range offer.codecs {
			if strings.EqualFold(o.name, want.name) {
				codecs = append(codecs, o)
			}
		}
	}
	c := p.newRTP(offer)
	c.ds = ds
	var crypto *sdpCrypto
	if offer.crypto != nil && !o.plainOnly {
		crypto, _ = newCrypto(offer.crypto.tag)
		c.key = crypto.key
	}
	p.mu.Lock()
	p.calls[req.CallID().Value()] = c
	p.mu.Unlock()
	answer := sdpDesc{ip: offer.ip, port: offer.port, codecs: codecs}
	if crypto != nil {
		answer.crypto = offer.crypto
	}
	c.apply(answer)
	if err := ds.RespondSDP(buildSDP(net.IPv4(127, 0, 0, 1), c.port(), 7, 1, codecs, crypto)); err != nil {
		return
	}
	p.incoming <- c
	<-ds.Context().Done()
}

func (p *peer) dial(t *testing.T, target string, secure bool, codecs []codec, headers ...sip.Header) (*peerCall, error) {
	t.Helper()
	var uri sip.Uri
	if err := sip.ParseUri(target, &uri); err != nil {
		t.Fatal(err)
	}
	c := p.newRTP(sdpDesc{})
	var crypto *sdpCrypto
	if secure {
		crypto, _ = newCrypto(1)
		c.key = crypto.key
	}
	req := sip.NewRequest(sip.INVITE, uri)
	req.SetTransport(strings.ToUpper(p.network))
	for _, h := range headers {
		req.AppendHeader(h)
	}
	req.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
	req.SetBody(buildSDP(net.IPv4(127, 0, 0, 1), c.port(), 9, 1, codecs, crypto))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	dc, err := p.dua.WriteInvite(ctx, req)
	if err == nil {
		err = dc.WaitAnswer(ctx, sipgo.AnswerOptions{})
	}
	if err != nil {
		_ = c.conn.Close()
		return nil, err
	}
	if err := dc.Ack(ctx); err != nil {
		t.Fatal(err)
	}
	c.dc = dc
	p.mu.Lock()
	p.calls[req.CallID().Value()] = c
	p.mu.Unlock()
	ans, err := parseSDP(dc.InviteResponse.Body())
	if err != nil {
		t.Fatal(err)
	}
	c.apply(ans)
	t.Cleanup(func() { _ = c.conn.Close() })
	return c, nil
}

func (p *peer) onRefer(req *sip.Request, tx sip.ServerTransaction) {
	p.reqs <- req
	c := p.call(req)
	if c == nil {
		_ = tx.Respond(sip.NewResponseFromRequest(req, 481, "No Call", nil))
		return
	}
	notify := sip.NewRequest(sip.NOTIFY, c.target())
	notify.SetTransport(strings.ToUpper(p.network))
	notify.AppendHeader(sip.NewHeader("Event", "refer"))
	notify.AppendHeader(sip.NewHeader("Subscription-State", "terminated;reason=noresource"))
	notify.AppendHeader(sip.NewHeader("Content-Type", "message/sipfrag;version=2.0"))
	notify.SetBody([]byte(fmt.Sprintf("SIP/2.0 %d Done", p.options().referNotify)))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	if p.options().referBye {
		defer cancel()
		_, _ = c.dialog().Do(ctx, notify)
		if c.ds != nil {
			_ = c.ds.Bye(ctx)
		} else {
			_ = c.dc.Bye(ctx)
		}
		_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusAccepted, "Accepted", nil))
		return
	}
	_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusAccepted, "Accepted", nil))
	go func() {
		defer cancel()
		_, _ = c.dialog().Do(ctx, notify)
	}()
}

var authField = regexp.MustCompile(`(\w+)="?([^",]*)"?`)

func (p *peer) authorized(req *sip.Request) bool {
	h := req.GetHeader("Authorization")
	if h == nil {
		return false
	}
	f := map[string]string{}
	for _, m := range authField.FindAllStringSubmatch(strings.TrimPrefix(h.Value(), "Digest "), -1) {
		f[strings.ToLower(m[1])] = m[2]
	}
	o := p.options()
	pass, ok := o.users[f["username"]]
	if !ok {
		return false
	}
	sum := func(s string) string { h := md5.Sum([]byte(s)); return hex.EncodeToString(h[:]) }
	ha1 := sum(f["username"] + ":" + o.realm + ":" + pass)
	ha2 := sum(req.Method.String() + ":" + f["uri"])
	return f["response"] == sum(ha1+":"+f["nonce"]+":"+ha2)
}

func (p *peer) onRegister(req *sip.Request, tx sip.ServerTransaction) {
	if !p.authorized(req) {
		res := sip.NewResponseFromRequest(req, sip.StatusUnauthorized, "Unauthorized", nil)
		res.AppendHeader(sip.NewHeader("WWW-Authenticate", `Digest realm="`+p.options().realm+`", nonce="n0nce", algorithm=MD5`))
		_ = tx.Respond(res)
		return
	}
	p.reqs <- req
	o := p.options()
	if o.refuseReg {
		_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusForbidden, "Forbidden", nil))
		return
	}
	user := req.To().Address.User
	p.mu.Lock()
	if exp := req.GetHeader("Expires"); exp != nil && exp.Value() == "0" {
		delete(p.bindings, user)
	} else if ct := req.Contact(); ct != nil {
		p.bindings[user] = ct.Address.String()
	}
	p.mu.Unlock()
	res := sip.NewResponseFromRequest(req, sip.StatusOK, "OK", nil)
	if exp := req.GetHeader("Expires"); exp != nil {
		res.AppendHeader(sip.NewHeader("Expires", exp.Value()))
		if o.grantExpires != "" && exp.Value() != "0" {
			res.AppendHeader(sip.NewHeader("Contact", "<"+req.Contact().Address.String()+">;expires="+o.grantExpires))
		}
	}
	_ = tx.Respond(res)
}

func (p *peer) binding(user string) string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.bindings[user]
}

func sine(samples int, freq float64, amp float64, rate int, offset int) []byte {
	out := make([]byte, 2*samples)
	for i := 0; i < samples; i++ {
		v := int16(amp * math.Sin(2*math.Pi*freq*float64(i+offset)/float64(rate)))
		binary.LittleEndian.PutUint16(out[2*i:], uint16(v))
	}
	return out
}

func rms(pcm []byte) float64 {
	n := len(pcm) / 2
	if n == 0 {
		return 0
	}
	var sum float64
	for i := 0; i < n; i++ {
		v := float64(int16(binary.LittleEndian.Uint16(pcm[2*i:])))
		sum += v * v
	}
	return math.Sqrt(sum / float64(n))
}

func decodePayload(pt uint8, payload []byte) []byte {
	if pt == 8 {
		return g711.AlawToPCM16(nil, payload)
	}
	return g711.UlawToPCM16(nil, payload)
}
