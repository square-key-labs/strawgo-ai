package sip

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/emiago/sipgo"
	"github.com/emiago/sipgo/sip"
	"github.com/square-key-labs/strawgo-ai/src/logger"
)

type MediaEncryption int

const (
	MediaEncryptionNone MediaEncryption = iota
	MediaEncryptionSRTP
)

const (
	unregisterTimeout = 2 * time.Second
	registerRetry     = 20 * time.Second
)

var (
	ErrSRTPRequired  = errors.New("sip: the far end did not accept SRTP")
	ErrEndpointState = errors.New("sip: endpoint is not running")
)

type Registration struct {
	Registrar string
	Domain    string
	Username  string
	Password  string
	Expiry    time.Duration
	OnChange  func(registered bool, err error)
}

type TLSConfig struct {
	CAFile       string
	ServerName   string
	Certificates []tls.Certificate
}

type CallHandler func(ctx context.Context, c *Call) error

type Config struct {
	Transport       string
	Host            string
	Port            int
	ExternalHost    string
	User            string
	Registration    *Registration
	TLS             TLSConfig
	MediaEncryption MediaEncryption
	ManualAnswer    bool
	Handler         CallHandler
	Params          Params
	Logger          *slog.Logger
}

type DialOptions struct {
	Headers map[string]string
}

type Endpoint struct {
	cfg     Config
	params  Params
	network string
	log     *logger.Logger

	ua        *sipgo.UserAgent
	client    *sipgo.Client
	listeners []io.Closer
	addr      string
	bindIP    net.IP
	mediaIP   net.IP

	ctx    context.Context
	cancel context.CancelFunc

	mu         sync.Mutex
	contact    sip.ContactHeader
	calls      map[string]*Call
	started    bool
	closed     bool
	regReq     *sip.Request
	regDone    chan struct{}
	registered bool
}

func NewEndpoint(cfg Config) (*Endpoint, error) {
	network := strings.ToLower(cfg.Transport)
	if network == "" {
		network = "udp"
	}
	switch network {
	case "udp", "tcp", "tls":
	default:
		return nil, fmt.Errorf("sip: unsupported transport %q", cfg.Transport)
	}
	if cfg.Host == "" {
		cfg.Host = "0.0.0.0"
	}
	if cfg.User == "" {
		cfg.User = "strawgo"
		if cfg.Registration != nil && cfg.Registration.Username != "" {
			cfg.User = cfg.Registration.Username
		}
	}
	if r := cfg.Registration; r != nil {
		reg := *r
		if reg.Registrar == "" {
			return nil, errors.New("sip: Registration.Registrar is required")
		}
		if reg.Domain == "" {
			host, _, err := net.SplitHostPort(reg.Registrar)
			if err != nil {
				host = reg.Registrar
			}
			reg.Domain = host
		}
		if reg.Expiry == 0 {
			reg.Expiry = DefaultRegisterExpiry
		}
		cfg.Registration = &reg
	}
	bindIP := net.ParseIP(cfg.Host)
	if bindIP == nil {
		return nil, fmt.Errorf("sip: Host %q is not an IP address", cfg.Host)
	}
	mediaIP := bindIP
	if cfg.ExternalHost != "" {
		if ip := net.ParseIP(cfg.ExternalHost); ip != nil {
			mediaIP = ip
		}
	}
	if mediaIP.IsUnspecified() {
		mediaIP = firstInterfaceIP()
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelWarn}))
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &Endpoint{
		cfg:     cfg,
		params:  cfg.Params.withDefaults(),
		network: network,
		log:     logger.WithPrefix("SIPEndpoint"),
		bindIP:  bindIP,
		mediaIP: mediaIP,
		ctx:     ctx,
		cancel:  cancel,
		calls:   make(map[string]*Call),
	}, nil
}

func firstInterfaceIP() net.IP {
	addrs, _ := net.InterfaceAddrs()
	for _, a := range addrs {
		if n, ok := a.(*net.IPNet); ok && n.IP.To4() != nil && !n.IP.IsLoopback() {
			return n.IP
		}
	}
	return net.IPv4(127, 0, 0, 1)
}

func (e *Endpoint) Addr() string { return e.addr }

func (e *Endpoint) Registered() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.registered
}

func (e *Endpoint) clientTLS() (*tls.Config, error) {
	conf := &tls.Config{MinVersion: tls.VersionTLS12, ServerName: e.cfg.TLS.ServerName}
	if e.cfg.TLS.CAFile != "" {
		pem, err := os.ReadFile(e.cfg.TLS.CAFile)
		if err != nil {
			return nil, fmt.Errorf("sip: read CA file: %w", err)
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(pem) {
			return nil, fmt.Errorf("sip: no certificates in CA file %s", e.cfg.TLS.CAFile)
		}
		conf.RootCAs = pool
	}
	return conf, nil
}

func (e *Endpoint) listen() (func(*sipgo.Server), int, error) {
	hostport := net.JoinHostPort(e.cfg.Host, strconv.Itoa(e.cfg.Port))
	switch e.network {
	case "udp":
		conn, err := net.ListenPacket("udp", hostport)
		if err != nil {
			return nil, 0, err
		}
		e.listeners = append(e.listeners, conn)
		return func(s *sipgo.Server) { _ = s.ServeUDP(conn) }, conn.LocalAddr().(*net.UDPAddr).Port, nil
	case "tcp":
		l, err := net.Listen("tcp", hostport)
		if err != nil {
			return nil, 0, err
		}
		e.listeners = append(e.listeners, l)
		return func(s *sipgo.Server) { _ = s.ServeTCP(l) }, l.Addr().(*net.TCPAddr).Port, nil
	}
	if len(e.cfg.TLS.Certificates) == 0 {
		return nil, 0, nil
	}
	l, err := tls.Listen("tcp", hostport, &tls.Config{MinVersion: tls.VersionTLS12, Certificates: e.cfg.TLS.Certificates})
	if err != nil {
		return nil, 0, err
	}
	e.listeners = append(e.listeners, l)
	return func(s *sipgo.Server) { _ = s.ServeTLS(l) }, l.Addr().(*net.TCPAddr).Port, nil
}

func (e *Endpoint) Start(ctx context.Context) error {
	e.mu.Lock()
	if e.started || e.closed {
		e.mu.Unlock()
		return ErrEndpointState
	}
	e.started = true
	e.mu.Unlock()
	tlsConf, err := e.clientTLS()
	if err != nil {
		return err
	}
	serve, port, err := e.listen()
	if err != nil {
		return err
	}
	e.addr = net.JoinHostPort(e.cfg.Host, strconv.Itoa(port))
	advertise := e.mediaIP.String()
	if e.cfg.ExternalHost != "" {
		advertise = e.cfg.ExternalHost
	}
	ua, err := sipgo.NewUA(sipgo.WithUserAgent(e.cfg.User), sipgo.WithUserAgentHostname(advertise), sipgo.WithUserAgenTLSConfig(tlsConf))
	if err != nil {
		e.closeListeners()
		return err
	}
	e.ua = ua
	opts := []sipgo.ClientOption{sipgo.WithClientLogger(e.cfg.Logger), sipgo.WithClientHostname(advertise), sipgo.WithClientNAT()}
	if e.network == "udp" && !e.bindIP.IsUnspecified() {
		opts = append(opts, sipgo.WithClientConnectionAddr(net.JoinHostPort(e.cfg.Host, strconv.Itoa(port))))
	}
	if e.client, err = sipgo.NewClient(ua, opts...); err != nil {
		_ = e.Close()
		return err
	}
	srv, err := sipgo.NewServer(ua, sipgo.WithServerLogger(e.cfg.Logger))
	if err != nil {
		_ = e.Close()
		return err
	}
	contact := sip.ContactHeader{Address: sip.Uri{Scheme: "sip", User: e.cfg.User, Host: advertise, Port: port, UriParams: sip.NewParams(), Headers: sip.NewParams()}}
	contact.Address.UriParams.Add("transport", e.network)
	e.mu.Lock()
	e.contact = contact
	e.mu.Unlock()
	srv.OnInvite(e.onInvite)
	srv.OnAck(e.onAck)
	srv.OnBye(e.onBye)
	srv.OnInfo(e.onInfo)
	srv.OnNotify(e.onNotify)
	srv.OnCancel(func(req *sip.Request, tx sip.ServerTransaction) {
		_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusCallTransactionDoesNotExists, "Call/Transaction Does Not Exist", nil))
	})
	srv.OnRefer(func(req *sip.Request, tx sip.ServerTransaction) {
		_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusNotImplemented, "Not Implemented", nil))
	})
	srv.OnOptions(func(req *sip.Request, tx sip.ServerTransaction) {
		res := sip.NewResponseFromRequest(req, sip.StatusOK, "OK", nil)
		res.AppendHeader(sip.NewHeader("Allow", "INVITE, ACK, BYE, CANCEL, OPTIONS, INFO, NOTIFY"))
		_ = tx.Respond(res)
	})
	if serve != nil {
		go serve(srv)
	}
	if e.network == "udp" {
		awaitUDPListener(ua, e.listeners[0].(net.PacketConn).LocalAddr().String())
	}
	if e.cfg.Registration != nil {
		if err := e.register(ctx); err != nil {
			_ = e.Close()
			return err
		}
	}
	return nil
}

func awaitUDPListener(ua *sipgo.UserAgent, addr string) {
	pool := ua.TransportLayer().Pool("udp")
	for range 1000 {
		if c := pool.Get(addr); c != nil {
			c.Ref(-1)
			return
		}
		time.Sleep(time.Millisecond)
	}
}

func (e *Endpoint) dialogUA() *sipgo.DialogUA {
	e.mu.Lock()
	defer e.mu.Unlock()
	return &sipgo.DialogUA{Client: e.client, ContactHDR: *e.contact.Clone()}
}

func (e *Endpoint) currentContact() *sip.ContactHeader {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.contact.Clone()
}

func (e *Endpoint) registrarRoute() (sip.Header, error) {
	host, port, err := sip.ParseAddr(e.cfg.Registration.Registrar)
	if err != nil {
		return nil, err
	}
	route := sip.Uri{Scheme: "sip", Host: host, Port: port, UriParams: sip.NewParams(), Headers: sip.NewParams()}
	route.UriParams.Add("lr", "")
	route.UriParams.Add("transport", e.network)
	return sip.NewHeader("Route", "<"+route.String()+">"), nil
}

func (e *Endpoint) register(ctx context.Context) error {
	r := e.cfg.Registration
	aor := sip.Uri{Scheme: "sip", User: r.Username, Host: r.Domain}
	req := sip.NewRequest(sip.REGISTER, sip.Uri{Scheme: "sip", Host: r.Domain})
	req.SetTransport(strings.ToUpper(e.network))
	req.SetDestination(r.Registrar)
	from := &sip.FromHeader{Address: aor, Params: sip.NewParams()}
	from.Params.Add("tag", sip.GenerateTagN(16))
	req.AppendHeader(from)
	req.AppendHeader(&sip.ToHeader{Address: aor, Params: sip.NewParams()})
	req.AppendHeader(e.currentContact())
	e.regReq = req
	expiry, err := e.sendRegister(ctx, r.Expiry)
	if err != nil {
		return fmt.Errorf("sip: register: %w", err)
	}
	e.setRegistered(true, nil)
	e.log.Info("registered %s@%s via %s", r.Username, r.Domain, r.Registrar)
	e.regDone = make(chan struct{})
	go e.keepRegistered(expiry)
	return nil
}

func (e *Endpoint) sendRegister(ctx context.Context, expiry time.Duration) (time.Duration, error) {
	req := e.regReq
	r := e.cfg.Registration
	req.RemoveHeader("Expires")
	exp := sip.ExpiresHeader(uint32(expiry / time.Second))
	req.AppendHeader(&exp)
	res, err := e.registerOnce(ctx, req)
	if err != nil {
		return 0, err
	}
	if contact := req.Contact(); contact != nil && contact.Address.Port == 0 && expiry > 0 {
		if via := req.Via(); via != nil {
			contact.Address.Host, contact.Address.Port = via.Host, via.Port
			e.mu.Lock()
			e.contact.Address.Host, e.contact.Address.Port = via.Host, via.Port
			e.mu.Unlock()
			if res, err = e.registerOnce(ctx, req); err != nil {
				return 0, err
			}
		}
	}
	if res.StatusCode == sip.StatusUnauthorized || res.StatusCode == sip.StatusProxyAuthRequired {
		req.RemoveHeader("Authorization")
		req.RemoveHeader("Proxy-Authorization")
		res, err = e.client.DoDigestAuth(ctx, req, res, sipgo.DigestAuth{Username: r.Username, Password: r.Password})
		if err != nil {
			return 0, err
		}
	}
	if res.StatusCode != sip.StatusOK {
		return 0, fmt.Errorf("registrar answered %d %s", res.StatusCode, res.Reason)
	}
	return grantedExpiry(res, req.Contact(), expiry), nil
}

func grantedExpiry(res *sip.Response, ours *sip.ContactHeader, requested time.Duration) time.Duration {
	seconds := func(v string) (time.Duration, bool) {
		n, err := strconv.Atoi(strings.TrimSpace(v))
		return time.Duration(n) * time.Second, err == nil && n > 0
	}
	for _, h := range res.GetHeaders("Contact") {
		for _, v := range strings.Split(h.Value(), ",") {
			var uri sip.Uri
			params := sip.NewParams()
			if _, err := sip.ParseAddressValue(strings.TrimSpace(v), &uri, &params); err != nil || ours == nil {
				continue
			}
			if uri.User != ours.Address.User || !strings.EqualFold(uri.Host, ours.Address.Host) || uri.Port != ours.Address.Port {
				continue
			}
			if exp, ok := params.Get("expires"); ok {
				if d, ok := seconds(exp); ok {
					return d
				}
			}
		}
	}
	if h := res.GetHeader("Expires"); h != nil {
		if d, ok := seconds(h.Value()); ok {
			return d
		}
	}
	return requested
}

func (e *Endpoint) setRegistered(ok bool, err error) {
	e.mu.Lock()
	changed := e.registered != ok
	e.registered = ok
	e.mu.Unlock()
	if cb := e.cfg.Registration.OnChange; changed && cb != nil {
		cb(ok, err)
	}
}

func (e *Endpoint) registerOnce(ctx context.Context, req *sip.Request) (*sip.Response, error) {
	req.RemoveHeader("Via")
	req.RemoveHeader("Authorization")
	req.RemoveHeader("Proxy-Authorization")
	return e.client.Do(ctx, req, sipgo.ClientRequestRegisterBuild)
}

func (e *Endpoint) keepRegistered(expiry time.Duration) {
	defer close(e.regDone)
	for {
		wait := expiry * 3 / 4
		if wait <= 0 {
			wait = 30 * time.Second
		}
		select {
		case <-e.ctx.Done():
			return
		case <-time.After(wait):
		}
		ctx, cancel := context.WithTimeout(e.ctx, min(max(expiry-wait, 2*time.Second), 32*time.Second))
		next, err := e.sendRegister(ctx, e.cfg.Registration.Expiry)
		cancel()
		if err != nil {
			if e.ctx.Err() != nil {
				return
			}
			e.log.Warn("re-register: %v", err)
			e.setRegistered(false, err)
			expiry = min(expiry, registerRetry)
			continue
		}
		e.setRegistered(true, nil)
		expiry = next
	}
}

func (e *Endpoint) Close() error {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil
	}
	e.closed = true
	calls := make([]*Call, 0, len(e.calls))
	for _, c := range e.calls {
		calls = append(calls, c)
	}
	e.mu.Unlock()
	var wg sync.WaitGroup
	for _, c := range calls {
		wg.Go(func() { _ = c.Close() })
	}
	wg.Wait()
	e.cancel()
	if e.regDone != nil {
		<-e.regDone
		ctx, cancel := context.WithTimeout(context.Background(), unregisterTimeout)
		if _, err := e.sendRegister(ctx, 0); err != nil {
			e.log.Debug("unregister: %v", err)
		}
		cancel()
		e.mu.Lock()
		e.registered = false
		e.mu.Unlock()
	}
	e.closeListeners()
	if e.client != nil {
		_ = e.client.Close()
	}
	if e.ua != nil {
		return e.ua.Close()
	}
	return nil
}

func (e *Endpoint) closeListeners() {
	for _, l := range e.listeners {
		_ = l.Close()
	}
	e.listeners = nil
}

func (e *Endpoint) track(c *Call) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return false
	}
	e.calls[c.CallID()] = c
	return true
}

func (e *Endpoint) untrack(c *Call) {
	e.mu.Lock()
	if e.calls[c.CallID()] == c {
		delete(e.calls, c.CallID())
	}
	e.mu.Unlock()
}

func (e *Endpoint) callFor(req *sip.Request) *Call {
	id := req.CallID()
	if id == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.calls[id.Value()]
}

func noCall(req *sip.Request, tx sip.ServerTransaction) {
	_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusCallTransactionDoesNotExists, "Call/Transaction Does Not Exist", nil))
}

func (e *Endpoint) onAck(req *sip.Request, tx sip.ServerTransaction) {
	if c := e.callFor(req); c != nil {
		c.onAck(req, tx)
	}
}

func (e *Endpoint) onBye(req *sip.Request, tx sip.ServerTransaction) {
	c := e.callFor(req)
	if c == nil {
		noCall(req, tx)
		return
	}
	c.mu.Lock()
	reply := byeReply{ServerTransaction: tx, headers: c.hangupHeaders}
	c.mu.Unlock()
	var err error
	if c.server != nil {
		err = c.server.ReadBye(req, reply)
	} else {
		err = c.client.ReadBye(req, reply)
	}
	if errors.Is(err, sipgo.ErrDialogInvalidCseq) {
		_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusInternalServerError, "Server Internal Error", nil))
		return
	}
	c.end(RemoteHangup)
}

type byeReply struct {
	sip.ServerTransaction
	headers []sip.Header
}

func (t byeReply) Respond(res *sip.Response) error {
	for _, h := range t.headers {
		res.AppendHeader(sip.HeaderClone(h))
	}
	return t.ServerTransaction.Respond(res)
}

func (e *Endpoint) onInfo(req *sip.Request, tx sip.ServerTransaction) {
	c := e.callFor(req)
	if c == nil {
		noCall(req, tx)
		return
	}
	_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusOK, "OK", nil))
	c.onInfo(req)
}

func (e *Endpoint) onNotify(req *sip.Request, tx sip.ServerTransaction) {
	c := e.callFor(req)
	if c == nil {
		noCall(req, tx)
		return
	}
	_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusOK, "OK", nil))
	c.onNotify(req)
}

func (e *Endpoint) onInvite(req *sip.Request, tx sip.ServerTransaction) {
	if to := req.To(); to != nil && to.Params.Has("tag") {
		if c := e.callFor(req); c != nil {
			c.onReInvite(req, tx)
			return
		}
		noCall(req, tx)
		return
	}
	offer, offerErr := parseSDP(req.Body())
	ds, err := e.dialogUA().ReadInvite(req, tx)
	if err != nil {
		e.log.Warn("read INVITE: %v", err)
		_ = tx.Respond(sip.NewResponseFromRequest(req, sip.StatusBadRequest, "Bad Request", nil))
		return
	}
	c, err := newCall(e, Inbound, ds, nil)
	if err != nil {
		_ = ds.Respond(sip.StatusInternalServerError, "Server Internal Error", nil)
		return
	}
	c.offer = offer
	if !e.track(c) {
		_ = c.Reject(sip.StatusServiceUnavailable, "Service Unavailable", nil)
		return
	}
	defer c.Close()
	switch {
	case offerErr != nil:
		e.log.Warn("refusing call %s: %v", c.CallID(), offerErr)
		_ = c.Reject(488, "Not Acceptable Here", nil)
		return
	case e.cfg.MediaEncryption == MediaEncryptionSRTP && offer.crypto == nil:
		e.log.Warn("refusing call %s: SRTP required but not offered", c.CallID())
		_ = c.Reject(488, "Not Acceptable Here", nil)
		return
	case e.cfg.Handler == nil:
		_ = c.Reject(sip.StatusTemporarilyUnavailable, "Temporarily Unavailable", nil)
		return
	}
	_ = ds.Respond(sip.StatusRinging, "Ringing", nil)
	if !e.cfg.ManualAnswer {
		if err := c.Answer(); err != nil {
			e.log.Warn("answer %s: %v", c.CallID(), err)
			return
		}
	}
	if err := e.cfg.Handler(e.ctx, c); err != nil {
		e.log.Warn("call %s handler: %v", c.CallID(), err)
	}
}

func (e *Endpoint) Dial(ctx context.Context, target string, opts DialOptions) (*Call, error) {
	e.mu.Lock()
	running := e.started && !e.closed && e.client != nil
	e.mu.Unlock()
	if !running {
		return nil, ErrEndpointState
	}
	uri, err := e.targetURI(target, "")
	if err != nil {
		return nil, err
	}
	hdrs, err := sipHeaders(opts.Headers)
	if err != nil {
		return nil, err
	}
	c, err := newCall(e, Outbound, nil, nil)
	if err != nil {
		return nil, err
	}
	body, err := c.media.offer(e.cfg.MediaEncryption == MediaEncryptionSRTP)
	if err != nil {
		c.end("dial failed")
		return nil, err
	}
	req := sip.NewRequest(sip.INVITE, uri)
	req.SetTransport(strings.ToUpper(e.network))
	for _, h := range hdrs {
		req.AppendHeader(h)
	}
	answer := sipgo.AnswerOptions{}
	if r := e.cfg.Registration; r != nil {
		route, err := e.registrarRoute()
		if err != nil {
			c.end("dial failed")
			return nil, err
		}
		req.AppendHeader(route)
		if req.From() == nil {
			from := &sip.FromHeader{Address: sip.Uri{Scheme: "sip", User: r.Username, Host: r.Domain}, Params: sip.NewParams()}
			from.Params.Add("tag", sip.GenerateTagN(16))
			req.AppendHeader(from)
		}
		answer.Username, answer.Password = r.Username, r.Password
	}
	req.AppendHeader(sip.NewHeader("Content-Type", "application/sdp"))
	req.SetBody(body)
	dc, err := e.dialogUA().WriteInvite(ctx, req)
	if err == nil {
		c.attachClient(dc)
		err = dc.WaitAnswer(ctx, answer)
	}
	tracked := err == nil && e.track(c)
	if err == nil {
		err = dc.Ack(ctx)
	}
	if err != nil {
		if dc != nil {
			_ = dc.Close()
		}
		c.end("dial failed")
		return nil, err
	}
	c.setAnswered()
	if !tracked {
		_ = c.hangup(LocalHangup)
		return nil, ErrEndpointState
	}
	desc, err := parseSDP(dc.InviteResponse.Body())
	if err == nil {
		err = c.media.applyAnswer(desc)
	}
	if err != nil {
		_ = c.hangup(LocalHangup)
		return nil, err
	}
	c.established()
	return c, nil
}

func (e *Endpoint) targetURI(target, fallbackHost string) (sip.Uri, error) {
	if !strings.HasPrefix(target, "sip:") && !strings.HasPrefix(target, "sips:") {
		host := fallbackHost
		if r := e.cfg.Registration; r != nil {
			host = r.Domain
		}
		if host == "" {
			return sip.Uri{}, fmt.Errorf("sip: %q is not a SIP URI and there is no domain to dial it in", target)
		}
		target = "sip:" + target + "@" + host
	}
	var u sip.Uri
	if err := sip.ParseUri(target, &u); err != nil {
		return sip.Uri{}, fmt.Errorf("sip: parse %q: %w", target, err)
	}
	return u, nil
}
