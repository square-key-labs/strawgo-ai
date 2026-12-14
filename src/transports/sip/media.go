package sip

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"net"
	"sync"

	"github.com/pion/rtp"
	"github.com/pion/srtp/v3"
)

const srtpReplayWindow = 64

var (
	errSkipPacket    = errors.New("sip: unusable RTP packet")
	errRTCPPacket    = errors.New("sip: RTCP packet")
	errNoCrypto      = errors.New("sip: SRTP offered without a supported crypto attribute")
	errPlainRequired = errors.New("sip: SRTP required but the far end offered plain RTP")
)

type mediaSession struct {
	conn    *net.UDPConn
	ip      net.IP
	port    int
	sessID  uint64
	version uint64
	require bool

	mu          sync.Mutex
	remote      *net.UDPAddr
	dir         direction
	codecs      []codec
	localCrypto *sdpCrypto
	remoteKey   []byte
	enc         *srtp.Context
	dec         *srtp.Context

	seq    uint16
	ts     uint32
	ssrc   uint32
	raw    []byte
	out    []byte
	decBuf []byte
}

func newMediaSession(bindIP, advertise net.IP) (*mediaSession, error) {
	conn, err := net.ListenUDP("udp", &net.UDPAddr{IP: bindIP})
	if err != nil {
		return nil, err
	}
	var seed [14]byte
	_, _ = rand.Read(seed[:])
	return &mediaSession{
		conn:   conn,
		ip:     advertise,
		dir:    dirSendRecv,
		port:   conn.LocalAddr().(*net.UDPAddr).Port,
		sessID: binary.BigEndian.Uint64(seed[:8]) >> 1,
		seq:    binary.BigEndian.Uint16(seed[8:10]),
		ts:     binary.BigEndian.Uint32(seed[10:14]),
		ssrc:   binary.BigEndian.Uint32(seed[2:6]),
	}, nil
}

func newCrypto(tag int) (*sdpCrypto, error) {
	key := make([]byte, srtpKeySaltLen)
	if _, err := rand.Read(key); err != nil {
		return nil, err
	}
	return &sdpCrypto{tag: tag, key: key}, nil
}

func (m *mediaSession) offer(secure bool) ([]byte, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !secure {
		m.localCrypto = nil
	} else if m.localCrypto == nil {
		c, err := newCrypto(1)
		if err != nil {
			return nil, err
		}
		m.localCrypto = c
	}
	m.version++
	return buildSDP(m.ip, m.port, m.sessID, m.version, localCodecs, m.localCrypto), nil
}

func (m *mediaSession) answer(d sdpDesc) ([]byte, error) {
	if d.secure && d.crypto == nil {
		return nil, errNoCrypto
	}
	if m.require && d.crypto == nil {
		return nil, errPlainRequired
	}
	negotiated, err := negotiate(d.codecs)
	if err != nil {
		return nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	var crypto *sdpCrypto
	if d.crypto != nil {
		if m.localCrypto == nil {
			if m.localCrypto, err = newCrypto(d.crypto.tag); err != nil {
				return nil, err
			}
		}
		m.localCrypto.tag = d.crypto.tag
		crypto = m.localCrypto
	}
	if err := m.applyLocked(d, negotiated); err != nil {
		return nil, err
	}
	m.version++
	return renderSDP(m.ip, m.sessID, m.version, d.media, d.audio, audioLine(m.port, d.proto, negotiated, crypto, d.dir.reverse())), nil
}

func (m *mediaSession) applyAnswer(d sdpDesc) error {
	if d.secure && d.crypto == nil {
		return errNoCrypto
	}
	if m.require && d.crypto == nil {
		return ErrSRTPRequired
	}
	negotiated, err := negotiate(d.codecs)
	if err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.applyLocked(d, negotiated)
}

func (m *mediaSession) applyLocked(d sdpDesc, codecs []codec) error {
	m.remote = &net.UDPAddr{IP: d.ip, Port: d.port}
	m.codecs = codecs
	m.dir = d.dir
	if d.ip.IsUnspecified() {
		m.dir = dirInactive
	}
	if d.crypto == nil || m.localCrypto == nil {
		m.enc, m.dec, m.remoteKey, m.localCrypto = nil, nil, nil, nil
		return nil
	}
	if m.enc == nil {
		enc, err := srtp.CreateContext(m.localCrypto.key[:16], m.localCrypto.key[16:], srtp.ProtectionProfileAes128CmHmacSha1_80)
		if err != nil {
			return err
		}
		m.enc = enc
	}
	if !bytes.Equal(m.remoteKey, d.crypto.key) {
		dec, err := srtp.CreateContext(d.crypto.key[:16], d.crypto.key[16:], srtp.ProtectionProfileAes128CmHmacSha1_80,
			srtp.SRTPReplayProtection(srtpReplayWindow))
		if err != nil {
			return err
		}
		m.dec, m.remoteKey = dec, d.crypto.key
	}
	return nil
}

func (m *mediaSession) encrypted() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.enc != nil
}

func (m *mediaSession) remoteDirection() direction {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.dir
}

func (m *mediaSession) negotiated() []codec {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.codecs
}

func (m *mediaSession) writeRTP(payload []byte, pt uint8, marker bool, advance uint32) error {
	m.mu.Lock()
	remote, enc, dir := m.remote, m.enc, m.dir
	m.mu.Unlock()
	if remote == nil || !dir.receives() {
		m.ts += advance
		return nil
	}
	pkt := rtp.Packet{
		Header:  rtp.Header{Version: 2, Marker: marker, PayloadType: pt, SequenceNumber: m.seq, Timestamp: m.ts, SSRC: m.ssrc},
		Payload: payload,
	}
	m.seq++
	m.ts += advance
	n := pkt.MarshalSize()
	if cap(m.raw) < n {
		m.raw = make([]byte, n)
	}
	raw := m.raw[:n]
	if _, err := pkt.MarshalTo(raw); err != nil {
		return err
	}
	if enc != nil {
		out, err := enc.EncryptRTP(m.out[:0], raw, &pkt.Header)
		if err != nil {
			return err
		}
		m.out, raw = out, out
	}
	_, err := m.conn.WriteToUDP(raw, remote)
	return err
}

func (m *mediaSession) delay(n uint32) { m.ts += n }

func (m *mediaSession) read(buf []byte, pkt *rtp.Packet) error {
	n, _, err := m.conn.ReadFromUDP(buf)
	if err != nil {
		return err
	}
	data := buf[:n]
	if n < 8 || data[0]>>6 != 2 {
		return errSkipPacket
	}
	if pt := data[1] & 0x7f; pt >= 72 && pt <= 76 {
		return errRTCPPacket
	}
	if n < 12 {
		return errSkipPacket
	}
	m.mu.Lock()
	dec := m.dec
	m.mu.Unlock()
	if dec != nil {
		plain, err := dec.DecryptRTP(m.decBuf[:0], data, nil)
		if err != nil {
			return errSkipPacket
		}
		m.decBuf, data = plain, plain
	}
	if err := pkt.Unmarshal(data); err != nil {
		return errSkipPacket
	}
	return nil
}

func (m *mediaSession) close() error { return m.conn.Close() }
