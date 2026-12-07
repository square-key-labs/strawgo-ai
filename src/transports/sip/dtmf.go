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

type dtmfDetector struct {
	last uint32
	seen bool
}

func (d *dtmfDetector) detect(ts uint32, payload []byte) (frames.KeypadEntry, bool) {
	if len(payload) < 4 || (d.seen && d.last == ts) {
		return "", false
	}
	d.seen, d.last = true, ts
	return dtmfKey(payload[0])
}
