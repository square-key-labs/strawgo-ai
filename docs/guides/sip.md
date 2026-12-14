# SIP

Package `transports/sip` lets the bot answer and place SIP calls directly, with no media server or WebSocket bridge in between. It speaks SIP over UDP, TCP or TLS on a local port and carries G.711 audio over RTP or SRTP.

> [!WARNING]
> Every feature on this page was tested only over loopback, against a plain `sipgo` peer in the same process. None of it has been run against a real registrar, PBX, SBC or carrier. See [What was not tested](#what-was-not-tested).

## Before you begin

- Read [Transports overview](transports-overview.md). A SIP call works like a WebSocket session: one `*sip.Call` per call, one handler call per call, one pipeline per handler.
- Terms used on this page:
  - **Trunk mode**: the bot listens on a fixed port and the PBX or carrier sends INVITEs to it.
  - **Registration**: the bot logs in to a registrar with a username and password, and calls reach it through that registrar.
  - **REFER**: the SIP request that asks the far end to transfer the call.
  - **SRTP**: encrypted RTP. Keys are exchanged in the SDP (`a=crypto`, called SDES).

## Run the example

[`examples/sip`](../../examples/sip/main.go) answers every call with Deepgram, OpenAI and Cartesia.

```sh
DEEPGRAM_API_KEY=... OPENAI_API_KEY=... CARTESIA_API_KEY=... CARTESIA_VOICE_ID=... \
SIP_PORT=5060 go run ./examples/sip
```

| Variable | Meaning |
| --- | --- |
| `SIP_TRANSPORT` | `udp` (default), `tcp` or `tls` |
| `SIP_HOST`, `SIP_PORT` | listen address; port defaults to 5060 |
| `SIP_EXTERNAL_HOST` | address to advertise in Contact and SDP behind NAT |
| `SIP_REGISTRAR`, `SIP_DOMAIN`, `SIP_USERNAME`, `SIP_PASSWORD` | register with digest auth |
| `SIP_TLS_CA_FILE` | extra CA bundle used to verify the registrar's TLS certificate |
| `SIP_SRTP=required` | offer SRTP and refuse calls without it |
| `DIAL` | place one outbound call to this target at start-up |

## The API

```go
ep, err := sip.NewEndpoint(sip.Config{
	Transport: "udp",
	Port:      5060,
	Handler: func(ctx context.Context, call *sip.Call) error {
		task := pipeline.NewPipelineTask(pipeline.NewPipeline([]processors.FrameProcessor{
			call.Input(), stt, pair.User(), llmSvc, tts, call.Output(), pair.Assistant(),
		}))
		return task.Run(ctx)
	},
	Params: sip.Params{AudioInSampleRate: 16000},
})
err = ep.Start(ctx)
defer ep.Close()
```

- `Endpoint.Dial(ctx, target, sip.DialOptions{Headers: ...})` places a call. `target` is a SIP URI, or a bare user that is sent to the registration domain. The INVITE's From is `sip:<Registration.Username>@<Registration.Domain>` when registered, else `sip:<User>@<ExternalHost or media IP>`; a `From` in `Headers` replaces it.
- The handler returns when the call is over; the endpoint hangs up for you if it has not ended.
- `Endpoint.Close` hangs up every call, then unregisters. A call closed after our 200 OK but before the caller's ACK gets its BYE once the ACK arrives or the INVITE transaction times out (64 x T1, 32 s by default), as RFC 3261 section 15 requires; `Close` waits for it.
- Registration: the refresh interval comes from the `expires` parameter of our Contact in the registrar's 200, then its `Expires` header, then `Registration.Expiry`. The binding is refreshed at three quarters of that time. A failed refresh makes `Endpoint.Registered()` false and calls `Registration.OnChange(false, err)`; it is retried after at most 20 s, and success calls `OnChange(true, nil)`.

### Call control

| What | How |
| --- | --- |
| Hang up | push `EndFrame`; headers set with `Call.SetHangupHeaders` go on the BYE however the call ends (also the `rtp timeout` BYE) and on the 200 OK to the far end's BYE |
| Far end hangs up | `ClientDisconnectedFrame`, then `CancelTaskFrame`; `Call.CloseReason()` is `remote hangup` |
| Ringing call, decide later | `Config.ManualAnswer`, then `Call.Answer()` or `Call.Reject(status, reason, headers)` |
| Blind transfer | `TransferCallFrame` (and the `callcontrol` tools); REFER carries `Call.SetTransferHeaders` headers |
| Blind transfer, direct | `Call.Transfer(ctx, target, headers)` |
| Attended transfer | `Call.AttendedTransfer(ctx, target, headers)`: dials the target, then REFERs the caller with `Replaces` |
| No media | after `Params.RTPTimeout` (30 s by default, negative turns it off) with no RTP or RTCP received, the bot hangs up with reason `rtp timeout`. The clock starts at the answer and restarts when the media changes, so a call that never receives audio closes 30 s after the answer |
| SIP INFO received | `Params.OnSIPInfo(call, sip.Info{ContentType, Body})` |
| Encryption state | `Call.MediaEncrypted()` |
| Media changed by re-INVITE (hold, resume, codec, encryption) | `Params.OnMediaChange(call, sip.MediaState{Codec, Encrypted, Held})`; current value from `Call.MediaState()` |

A transfer succeeds only when the far end accepts the REFER and its NOTIFY reports a 2xx final status. A refused transfer leaves the call up and returns an error; a transfer with no outcome before `Params.TransferTimeout` returns `serializers.ErrTransferOutcomeUnknown`. After a successful transfer the call ends with reason `transferred` and the pipeline ends with `EndFrame`.

### Audio

- Codecs: PCMU and PCMA at 8 kHz, converted to and from the pipeline rate with Strawgo's G.711 codec and resampler. No Opus, no cgo.
- A re-INVITE that changes codec is answered and audio continues on the new codec.
- A re-INVITE without SDP gets our offer in the 200; the answer in the ACK is applied. An unusable answer in the ACK hangs up the call.
- Hold: the SDP direction is honoured (RFC 3264). A `sendonly` offer gets `recvonly`, `inactive` gets `inactive`, `recvonly` gets `sendonly`; `c=0.0.0.0` counts as inactive. While the far end does not receive, the bot sends no RTP. While it does not send, `Params.RTPTimeout` is suspended. A `sendrecv` re-INVITE resumes both. `MediaState.Held` is true whenever the far end's direction is not `sendrecv`.
- Answers keep one m-line per offered m-line; non-audio streams are rejected with port 0. The answer uses the offer's profile (`RTP/AVP`, `RTP/SAVP`, `RTP/SAVPF`).
- Jitter buffer: fixed, 40 ms by default (`Params.JitterBufferMin`), and rebased when a packet is more than `Params.JitterBufferMax` (60 ms) early or 20 ms late. `Params.DisableJitterBuffer` turns it off.
- DTMF: RFC 4733 `telephone-event` both ways. Received digits arrive as `InputDTMFFrame`, once per event even when end packets are retransmitted late (the last 8 event timestamps are remembered); `OutputDTMFFrame` and `OutputDTMFUrgentFrame` are sent as events.
- `InterruptionFrame` drops queued audio at once; the line carries silence until the next reply.

### SRTP

| `MediaEncryption` | Outbound | Inbound plain offer | Inbound SRTP offer |
| --- | --- | --- | --- |
| `MediaEncryptionNone` (default) | offers RTP | accepted | accepted and encrypted |
| `MediaEncryptionSRTP` | offers `RTP/SAVP`; hangs up and returns `ErrSRTPRequired` if the answer is plain | refused with 488 | accepted and encrypted |

- Re-INVITEs follow the same rules. With `MediaEncryptionSRTP` a plain re-INVITE is refused with 488 and the call keeps its keys. With `MediaEncryptionNone` an encrypted call may be moved to plain RTP by re-INVITE; `MediaEncrypted()` turns false and `OnMediaChange` reports `Encrypted: false`.
- `a=crypto` is read only on `RTP/SAVP` and `RTP/SAVPF` lines (RFC 4568). An `RTP/AVP` offer that carries `a=crypto` is answered as plain `RTP/AVP`, or refused with 488 when SRTP is required.
- Only `AES_CM_128_HMAC_SHA1_80` with one SDES inline key is supported. A key with an MKI, several keys, or session parameters (such as `UNENCRYPTED_SRTCP`) is not usable; an SRTP offer with no usable key is refused with 488. A key lifetime is accepted but never enforced: keys are not renewed during a call.
- Replay protection is on for received SRTP (64-packet window): a replayed packet is dropped. SRTCP is not used.

## Dependencies and licences

- [`emiago/sipgo`](https://github.com/emiago/sipgo) v1.7.5, BSD-2-Clause, for SIP signalling and digest auth; it pulls in `icholy/digest` (MIT) and `gobwas/ws` (MIT).
- `pion/sdp`, `pion/rtp` and `pion/srtp` (MIT) for SDP, RTP and SRTP.
- `emiago/diago` (MPL-2.0) is **not** used. Version v0.42.2 does not compile in this module: its WebRTC media file uses `pion/stun/v3` types while this module's `pion/webrtc` v4 needs `pion/ice/v4` with `stun/v4`. Diago also creates its SRTP contexts without replay protection; this transport enables it.

## What was not tested

Everything below has been tested only over loopback, against a `sipgo` peer written for the tests, or not at all:

- Digest auth interop with a real registrar or carrier (REGISTER and INVITE challenges were tested with an MD5 test registrar only).
- NAT: `ExternalHost`, symmetric RTP, keep-alives. No NAT traversal is done beyond advertising `ExternalHost`.
- TLS chains other than a self-signed test CA, and TLS without a local certificate (the bot then receives calls over the registration connection).
- SRTP interop with any other implementation.
- REFER outcomes from real PBXs: NOTIFY bodies, 202 versus 200, transfers that never send a NOTIFY.
- Attended transfer with `Replaces` against anything but the test peer, which only records the REFER.
- Hold and resume, re-INVITE without SDP (answer in ACK), SRTP downgrade and refusal by re-INVITE, and the registrar's granted expiry were tested only against the test peer, never a real PBX or phone.
- The no-ACK case was tested with SIP timers shortened for the test (T1 = 25 ms); with default timers the BYE comes about 32 s after the 200 OK.
- Session timers, PRACK, early media, UPDATE and RTCP are not implemented.
