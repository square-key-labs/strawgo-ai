package sip

import (
	"time"

	"github.com/square-key-labs/strawgo-ai/src/transports"
)

const (
	DefaultJitterBufferMin = 40 * time.Millisecond
	DefaultJitterBufferMax = 60 * time.Millisecond
	DefaultHangupTimeout   = 10 * time.Second
	DefaultTransferTimeout = 30 * time.Second
	DefaultRegisterExpiry  = 300 * time.Second
	DefaultRTPTimeout      = 30 * time.Second

	RTPTimeoutReason  = "rtp timeout"
	TransferredReason = "transferred"
	RemoteHangup      = "remote hangup"
	LocalHangup       = "local hangup"

	wireRate          = 8000
	audioChunk        = 20 * time.Millisecond
	chunkSamples      = wireRate * int(audioChunk/time.Millisecond) / 1000
	botSpeakingPeriod = 200 * time.Millisecond
	outputQueueSize   = 64
	dtmfToneTicks     = 5
	dtmfGapTicks      = 3
	dtmfEndRepeats    = 3
)

type Params struct {
	AudioInSampleRate    int
	DisableJitterBuffer  bool
	JitterBufferMin      time.Duration
	JitterBufferMax      time.Duration
	RTPTimeout           time.Duration
	BotStopTimeout       time.Duration
	HangupTimeout        time.Duration
	TransferTimeout      time.Duration
	OnClientConnected    func(*Call)
	OnClientDisconnected func(*Call)
	OnSIPInfo            func(*Call, Info)
	OnMediaChange        func(*Call, MediaState)
}

type MediaState struct {
	Codec     string
	Encrypted bool
	Held      bool
}

type Info struct {
	ContentType string
	Body        []byte
}

func (p Params) withDefaults() Params {
	def := func(v *time.Duration, d time.Duration) {
		if *v == 0 {
			*v = d
		}
	}
	def(&p.JitterBufferMin, DefaultJitterBufferMin)
	def(&p.JitterBufferMax, DefaultJitterBufferMax)
	def(&p.BotStopTimeout, transports.DefaultBotStopTimeout)
	def(&p.HangupTimeout, DefaultHangupTimeout)
	def(&p.TransferTimeout, DefaultTransferTimeout)
	def(&p.RTPTimeout, DefaultRTPTimeout)
	if p.JitterBufferMax < p.JitterBufferMin {
		p.JitterBufferMax = p.JitterBufferMin
	}
	return p
}
