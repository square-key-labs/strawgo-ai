package soniox

import (
	"encoding/json"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/services/reconnect"
)

const (
	reconnectWindow     = 20 * time.Second
	reconnectPingEvery  = reconnectWindow / 4
	reconnectTimeout    = reconnectWindow / 4
	reconnectRetryDelay = time.Second
	reconnectTick       = 250 * time.Millisecond
	maxHeldMessages     = 2000
)

type sentMessage struct {
	n   int
	msg reconnect.Message
}

type pendingPing struct {
	sent int
	at   time.Time
}

type streamReconnect struct {
	window     time.Duration
	pingEvery  time.Duration
	timeout    time.Duration
	retryDelay time.Duration
	tickEvery  time.Duration

	mu             sync.Mutex
	url            string
	token          string
	lastSeq        int
	sent           int
	unacked        []sentMessage
	held           []reconnect.Message
	pings          map[int]pendingPing
	nextPingID     int
	nextPingAt     time.Time
	disconnectedAt time.Time
	disabled       bool
	offline        bool
	resuming       bool
	resumeAt       time.Time
	attempt        bool
	retry          *time.Timer
}

func newStreamReconnect() *streamReconnect {
	return &streamReconnect{
		window:     reconnectWindow,
		pingEvery:  reconnectPingEvery,
		timeout:    reconnectTimeout,
		retryDelay: reconnectRetryDelay,
		tickEvery:  reconnectTick,
		offline:    true,
	}
}

type serverMessage struct {
	Type           string `json:"type"`
	ReconnectURL   string `json:"reconnect_url"`
	ReconnectToken string `json:"reconnect_token"`
	ID             int    `json:"id"`
	Seq            *int   `json:"seq"`
	LastRequest    int    `json:"last_request"`
	ErrorCode      any    `json:"error_code"`
	ErrorType      string `json:"error_type"`
	ErrorMessage   string `json:"error_message"`
	Finished       bool   `json:"finished"`
}

func (r *streamReconnect) resumableLocked() bool {
	if !r.disconnectedAt.IsZero() && time.Since(r.disconnectedAt) > r.window {
		r.disableLocked()
	}
	return !r.disabled && r.token != ""
}

func (r *streamReconnect) disableLocked() {
	r.disabled = true
	r.unacked = nil
	r.pings = nil
}

func (r *streamReconnect) restart(session *reconnect.Session) {
	r.mu.Lock()
	r.disableLocked()
	r.goOfflineLocked(session)
	r.mu.Unlock()
	session.Reconnect()
}

func (r *streamReconnect) endpoint() (string, bool, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.attempt = r.resumableLocked() && r.offline
	return r.url, r.attempt, r.offline && !r.attempt
}

func (r *streamReconnect) open(session *reconnect.Session, w reconnect.Writer, config []byte, fresh func()) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.stopRetryLocked()
	if r.attempt {
		r.resuming = true
		r.resumeAt = time.Now()
		data, err := json.Marshal(map[string]any{"type": "reconnect", "reconnect_token": r.token, "last_seq": r.lastSeq})
		if err != nil {
			return err
		}
		return w.WriteMessage(websocket.TextMessage, data)
	}
	fresh()
	session.Clear()
	r.url, r.token, r.lastSeq, r.sent = "", "", 0, 0
	r.unacked, r.pings = nil, nil
	r.disconnectedAt = time.Time{}
	r.disabled, r.resuming = false, false
	r.nextPingAt = time.Now().Add(r.pingEvery)
	if err := w.WriteMessage(websocket.TextMessage, config); err != nil {
		return err
	}
	for len(r.held) > 0 {
		m := r.held[0]
		if err := w.WriteMessage(m.Type, m.Data); err != nil {
			return err
		}
		r.held = r.held[1:]
		r.trackLocked(m)
	}
	r.held = nil
	r.offline = false
	return nil
}

func (r *streamReconnect) send(session *reconnect.Session, msg reconnect.Message) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.offline || r.resuming {
		if len(r.held) >= maxHeldMessages {
			r.held = r.held[1:]
			r.disableLocked()
		}
		r.held = append(r.held, msg)
		if !r.disabled {
			r.trackLocked(msg)
		}
		return
	}
	if r.disabled {
		session.SendDroppable(msg.Type, msg.Data)
		return
	}
	if session.Send(msg.Type, msg.Data) {
		r.trackLocked(msg)
	}
}

func (r *streamReconnect) keepalive(session *reconnect.Session, msg reconnect.Message) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.offline || r.resuming {
		return
	}
	if session.Send(msg.Type, msg.Data) && !r.disabled {
		r.trackLocked(msg)
	}
}

func (r *streamReconnect) trackLocked(msg reconnect.Message) {
	if len(r.unacked) >= maxHeldMessages {
		r.disableLocked()
		return
	}
	r.sent++
	r.unacked = append(r.unacked, sentMessage{n: r.sent, msg: msg})
}

func (r *streamReconnect) ackLocked(count int) {
	i := 0
	for i < len(r.unacked) && r.unacked[i].n <= count {
		i++
	}
	r.unacked = r.unacked[i:]
}

func (r *streamReconnect) dropped(session *reconnect.Session) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	resumable := r.resumableLocked()
	r.goOfflineLocked(session)
	return resumable
}

func (r *streamReconnect) goOfflineLocked(session *reconnect.Session) {
	if r.disconnectedAt.IsZero() {
		r.disconnectedAt = time.Now()
	}
	r.offline = true
	r.resuming = false
	r.pings = nil
	r.stopRetryLocked()
	session.Clear()
}

func (r *streamReconnect) stopRetryLocked() {
	if r.retry != nil {
		r.retry.Stop()
		r.retry = nil
	}
}

func (r *streamReconnect) consume(session *reconnect.Session, data []byte) bool {
	var msg serverMessage
	if json.Unmarshal(data, &msg) != nil {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.resuming {
		r.resuming = false
		if msg.Type != "reconnected" {
			if msg.ErrorType == "reconnect_failed" {
				r.disableLocked()
			}
			r.stopRetryLocked()
			r.retry = time.AfterFunc(r.retryDelay, func() {
				r.mu.Lock()
				retry := r.offline && !r.resuming
				r.mu.Unlock()
				if retry {
					session.Reconnect()
				}
			})
			return true
		}
		r.token = msg.ReconnectToken
		r.pings = nil
		r.ackLocked(msg.LastRequest)
		for _, m := range r.unacked {
			session.Send(m.msg.Type, m.msg.Data)
		}
		r.held = nil
		r.offline = false
		r.disconnectedAt = time.Time{}
		r.nextPingAt = time.Now().Add(r.pingEvery)
		return true
	}
	switch {
	case msg.ErrorType == "connection_replaced":
		return true
	case msg.Type == "reconnect":
		r.url, r.token = msg.ReconnectURL, msg.ReconnectToken
		return true
	case msg.Type == "pong":
		r.pongLocked(msg.ID)
		return true
	case msg.ErrorCode != nil || msg.Finished || r.token == "":
		r.disableLocked()
	case msg.Seq != nil:
		r.lastSeq = *msg.Seq
	}
	return false
}

func (r *streamReconnect) pongLocked(id int) {
	ping, ok := r.pings[id]
	if !ok {
		return
	}
	for pid, p := range r.pings {
		if !p.at.After(ping.at) {
			delete(r.pings, pid)
		}
	}
	r.ackLocked(ping.sent)
}

func (r *streamReconnect) tick(session *reconnect.Session) {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now()
	if r.resuming {
		if now.Sub(r.resumeAt) >= r.timeout {
			r.goOfflineLocked(session)
			session.Reconnect()
		}
		return
	}
	if r.offline || !r.resumableLocked() || !session.Connected() {
		return
	}
	for _, p := range r.pings {
		if now.Sub(p.at) >= r.timeout {
			r.goOfflineLocked(session)
			session.Reconnect()
			return
		}
	}
	if now.Before(r.nextPingAt) {
		return
	}
	r.nextPingAt = now.Add(r.pingEvery)
	r.nextPingID++
	data, _ := json.Marshal(map[string]any{"type": "ping", "id": r.nextPingID})
	if session.Send(websocket.TextMessage, data) {
		if r.pings == nil {
			r.pings = map[int]pendingPing{}
		}
		r.pings[r.nextPingID] = pendingPing{sent: r.sent, at: now}
	}
}
