package sip

import (
	"sort"
	"time"
)

type rtpPacket struct {
	seq     uint16
	ts      uint32
	ssrc    uint32
	pt      uint8
	payload []byte
}

type jitterBuffer struct {
	min, max time.Duration
	pkts     []rtpPacket
	anchor   time.Time
	ts0      uint32
	ssrc     uint32
	started  bool
	next     uint16
	released bool
}

func newJitterBuffer(min, max time.Duration) *jitterBuffer {
	return &jitterBuffer{min: min, max: max}
}

func (j *jitterBuffer) due(ts uint32) time.Time {
	return j.anchor.Add(time.Duration(int32(ts-j.ts0)) * time.Second / wireRate)
}

func (j *jitterBuffer) rebase(p rtpPacket, now time.Time) {
	j.ts0 = p.ts
	j.anchor = now.Add(j.min)
}

func (j *jitterBuffer) push(p rtpPacket, now time.Time) {
	if !j.started || p.ssrc != j.ssrc || absDur(j.due(p.ts).Sub(now)) > 2*time.Second {
		j.pkts = j.pkts[:0]
		j.ssrc, j.started, j.released = p.ssrc, true, false
		j.rebase(p, now)
	}
	if j.released && int16(p.seq-j.next) < 0 {
		return
	}
	switch due := j.due(p.ts); {
	case now.Sub(due) > audioChunk:
		j.rebase(p, now)
	case due.Sub(now) > j.max:
		j.rebase(p, now)
	}
	i := sort.Search(len(j.pkts), func(i int) bool { return int16(j.pkts[i].seq-p.seq) >= 0 })
	if i < len(j.pkts) && j.pkts[i].seq == p.seq {
		return
	}
	j.pkts = append(j.pkts, rtpPacket{})
	copy(j.pkts[i+1:], j.pkts[i:])
	j.pkts[i] = p
}

func (j *jitterBuffer) pop(now time.Time) (rtpPacket, bool) {
	if len(j.pkts) == 0 || j.due(j.pkts[0].ts).After(now) {
		return rtpPacket{}, false
	}
	p := j.pkts[0]
	j.pkts = j.pkts[:copy(j.pkts, j.pkts[1:])]
	j.next, j.released = p.seq+1, true
	return p, true
}

func (j *jitterBuffer) nextDue() (time.Time, bool) {
	if len(j.pkts) == 0 {
		return time.Time{}, false
	}
	return j.due(j.pkts[0].ts), true
}

func absDur(d time.Duration) time.Duration {
	if d < 0 {
		return -d
	}
	return d
}
