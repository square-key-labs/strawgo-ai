package sip

import "github.com/square-key-labs/strawgo-ai/src/frames"

const dtmfVolume = 10

func dtmfEvent(k frames.KeypadEntry) (byte, bool) {
	switch k {
	case frames.KeypadStar:
		return 10, true
	case frames.KeypadPound:
		return 11, true
	}
	if len(k) == 1 && k[0] >= '0' && k[0] <= '9' {
		return k[0] - '0', true
	}
	return 0, false
}

func dtmfKey(ev byte) (frames.KeypadEntry, bool) {
	switch {
	case ev <= 9:
		return frames.KeypadEntry(string(rune('0' + ev))), true
	case ev == 10:
		return frames.KeypadStar, true
	case ev == 11:
		return frames.KeypadPound, true
	}
	return "", false
}

func dtmfPayload(dst []byte, ev byte, end bool, duration uint16) []byte {
	flags := byte(dtmfVolume)
	if end {
		flags |= 0x80
	}
	return append(dst[:0], ev, flags, byte(duration>>8), byte(duration))
}

const dtmfRecent = 8

type dtmfDetector struct {
	recent [dtmfRecent]uint32
	n      int
}

func (d *dtmfDetector) detect(ts uint32, payload []byte) (frames.KeypadEntry, bool) {
	if len(payload) < 4 {
		return "", false
	}
	for i := 0; i < min(d.n, dtmfRecent); i++ {
		if d.recent[i] == ts {
			return "", false
		}
	}
	d.recent[d.n%dtmfRecent] = ts
	d.n++
	return dtmfKey(payload[0])
}
