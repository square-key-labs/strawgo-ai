package sip

import (
	"encoding/base64"
	"errors"
	"fmt"
	"net"
	"strconv"
	"strings"

	"github.com/pion/sdp/v3"
)

const (
	codecPCMU      = "PCMU"
	codecPCMA      = "PCMA"
	codecTelEvent  = "telephone-event"
	srtpSuite      = "AES_CM_128_HMAC_SHA1_80"
	srtpKeySaltLen = 30
)

var errNoCommonCodec = errors.New("sip: no common audio codec")

type codec struct {
	name string
	pt   uint8
}

var localCodecs = []codec{{codecPCMU, 0}, {codecPCMA, 8}, {codecTelEvent, 101}}

type sdpCrypto struct {
	tag int
	key []byte
}

type direction string

const (
	dirSendRecv direction = "sendrecv"
	dirSendOnly direction = "sendonly"
	dirRecvOnly direction = "recvonly"
	dirInactive direction = "inactive"
)

func (d direction) sends() bool    { return d == dirSendRecv || d == dirSendOnly }
func (d direction) receives() bool { return d == dirSendRecv || d == dirRecvOnly }

func (d direction) reverse() direction {
	switch d {
	case dirSendOnly:
		return dirRecvOnly
	case dirRecvOnly:
		return dirSendOnly
	}
	return d
}

type sdpMedia struct {
	media   string
	proto   string
	formats []string
}

type sdpDesc struct {
	ip     net.IP
	port   int
	proto  string
	secure bool
	codecs []codec
	crypto *sdpCrypto
	dir    direction
	media  []sdpMedia
	audio  int
}

func parseSDP(body []byte) (sdpDesc, error) {
	var s sdp.SessionDescription
	if err := s.Unmarshal(body); err != nil {
		return sdpDesc{}, fmt.Errorf("sip: parse SDP: %w", err)
	}
	var md *sdp.MediaDescription
	d := sdpDesc{dir: dirSendRecv, audio: -1}
	for i, m := range s.MediaDescriptions {
		d.media = append(d.media, sdpMedia{media: m.MediaName.Media, proto: strings.Join(m.MediaName.Protos, "/"), formats: m.MediaName.Formats})
		if md == nil && m.MediaName.Media == "audio" && m.MediaName.Port.Value != 0 {
			md, d.audio = m, i
		}
	}
	if md == nil {
		return sdpDesc{}, errors.New("sip: SDP has no audio stream")
	}
	for _, a := range s.Attributes {
		if dir, ok := parseDirection(a.Key); ok {
			d.dir = dir
		}
	}
	conn := s.ConnectionInformation
	if md.ConnectionInformation != nil {
		conn = md.ConnectionInformation
	}
	if conn == nil || conn.Address == nil {
		return sdpDesc{}, errors.New("sip: SDP has no connection address")
	}
	d.ip = net.ParseIP(conn.Address.Address)
	d.port = md.MediaName.Port.Value
	d.proto = d.media[d.audio].proto
	d.secure = strings.Contains(d.proto, "SAVP")
	if d.ip == nil {
		return sdpDesc{}, fmt.Errorf("sip: SDP connection address %q is not an IP", conn.Address.Address)
	}
	names := map[string]string{"0": codecPCMU, "8": codecPCMA}
	for _, a := range md.Attributes {
		switch a.Key {
		case "rtpmap":
			pt, enc, ok := strings.Cut(a.Value, " ")
			if !ok {
				continue
			}
			name, rate, _ := strings.Cut(enc, "/")
			if rate, _, _ = strings.Cut(rate, "/"); rate == "8000" {
				names[pt] = name
			} else {
				delete(names, pt)
			}
		case "crypto":
			if d.secure && d.crypto == nil {
				d.crypto = parseCrypto(a.Value)
			}
		default:
			if dir, ok := parseDirection(a.Key); ok {
				d.dir = dir
			}
		}
	}
	for _, f := range md.MediaName.Formats {
		pt, err := strconv.Atoi(f)
		if err != nil || pt < 0 || pt > 127 {
			continue
		}
		if name, ok := names[f]; ok {
			d.codecs = append(d.codecs, codec{name: name, pt: uint8(pt)})
		}
	}
	return d, nil
}

func parseCrypto(v string) *sdpCrypto {
	f := strings.Fields(v)
	if len(f) < 3 || f[1] != srtpSuite || !strings.HasPrefix(f[2], "inline:") {
		return nil
	}
	tag, err := strconv.Atoi(f[0])
	if err != nil {
		return nil
	}
	if len(f) > 3 || strings.Contains(f[2], ";") {
		return nil
	}
	parts := strings.Split(strings.TrimPrefix(f[2], "inline:"), "|")
	if len(parts) > 2 || (len(parts) == 2 && !validLifetime(parts[1])) {
		return nil
	}
	key, err := base64.StdEncoding.DecodeString(parts[0])
	if err != nil || len(key) != srtpKeySaltLen {
		return nil
	}
	return &sdpCrypto{tag: tag, key: key}
}

func validLifetime(v string) bool {
	if exp, ok := strings.CutPrefix(v, "2^"); ok {
		n, err := strconv.Atoi(exp)
		return err == nil && n > 0 && n <= 48
	}
	n, err := strconv.ParseUint(v, 10, 64)
	return err == nil && n > 0
}

func parseDirection(key string) (direction, bool) {
	switch d := direction(key); d {
	case dirSendRecv, dirSendOnly, dirRecvOnly, dirInactive:
		return d, true
	}
	return "", false
}

func negotiate(remote []codec) ([]codec, error) {
	var out []codec
	audio, dtmf := false, false
	for _, r := range remote {
		switch {
		case strings.EqualFold(r.name, codecPCMU), strings.EqualFold(r.name, codecPCMA):
			out = append(out, codec{name: strings.ToUpper(r.name), pt: r.pt})
			audio = true
		case strings.EqualFold(r.name, codecTelEvent) && !dtmf:
			out = append(out, codec{name: codecTelEvent, pt: r.pt})
			dtmf = true
		}
	}
	if !audio {
		return nil, errNoCommonCodec
	}
	return out, nil
}

func buildSDP(ip net.IP, port int, sessID, version uint64, codecs []codec, crypto *sdpCrypto) []byte {
	proto := "RTP/AVP"
	if crypto != nil {
		proto = "RTP/SAVP"
	}
	return renderSDP(ip, sessID, version, nil, 0, audioLine(port, proto, codecs, crypto, dirSendRecv))
}

func renderSDP(ip net.IP, sessID, version uint64, offered []sdpMedia, audio int, audioMedia string) []byte {
	family := "IP4"
	if ip.To4() == nil {
		family = "IP6"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "v=0\r\no=- %d %d IN %s %s\r\ns=strawgo\r\nc=IN %s %s\r\nt=0 0\r\n", sessID, version, family, ip, family, ip)
	if len(offered) == 0 {
		b.WriteString(audioMedia)
	}
	for i, m := range offered {
		if i == audio {
			b.WriteString(audioMedia)
			continue
		}
		fmt.Fprintf(&b, "m=%s 0 %s %s\r\n", m.media, m.proto, strings.Join(m.formats, " "))
	}
	return []byte(b.String())
}

func audioLine(port int, proto string, codecs []codec, crypto *sdpCrypto, dir direction) string {
	var b strings.Builder
	fmt.Fprintf(&b, "m=audio %d %s", port, proto)
	for _, c := range codecs {
		fmt.Fprintf(&b, " %d", c.pt)
	}
	b.WriteString("\r\n")
	for _, c := range codecs {
		fmt.Fprintf(&b, "a=rtpmap:%d %s/8000\r\n", c.pt, c.name)
		if c.name == codecTelEvent {
			fmt.Fprintf(&b, "a=fmtp:%d 0-16\r\n", c.pt)
		}
	}
	b.WriteString("a=ptime:20\r\n")
	if crypto != nil {
		fmt.Fprintf(&b, "a=crypto:%d %s inline:%s\r\n", crypto.tag, srtpSuite, base64.StdEncoding.EncodeToString(crypto.key))
	}
	fmt.Fprintf(&b, "a=%s\r\n", dir)
	return b.String()
}
