package deepgram

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	"github.com/square-key-labs/strawgo-ai/src/turns/user_stop"
)

type collector struct {
	*processors.BaseProcessor
	mu  sync.Mutex
	got []frames.Frame
}

func newCollector(name string) *collector {
	c := &collector{}
	c.BaseProcessor = processors.NewBaseProcessor(name, c)
	return c
}

func (c *collector) HandleFrame(_ context.Context, frame frames.Frame, _ frames.FrameDirection) error {
	c.mu.Lock()
	c.got = append(c.got, frame)
	c.mu.Unlock()
	return nil
}

func (c *collector) frames() []frames.Frame {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]frames.Frame(nil), c.got...)
}

func wire(t *testing.T, svc processors.FrameProcessor) (*collector, *collector) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	up, down := newCollector("up"), newCollector("down")
	up.Link(svc)
	svc.Link(down)
	for _, p := range []processors.FrameProcessor{up, svc, down} {
		if err := p.Start(ctx); err != nil {
			t.Fatal(err)
		}
	}
	t.Cleanup(func() {
		_ = svc.Stop()
		_ = up.Stop()
		_ = down.Stop()
		cancel()
	})
	return up, down
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func wsServer(t *testing.T, handler func(r *http.Request, conn *websocket.Conn)) string {
	t.Helper()
	upgrader := websocket.Upgrader{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		handler(r, conn)
	}))
	t.Cleanup(server.Close)
	return "ws" + strings.TrimPrefix(server.URL, "http")
}

func transcripts(fs []frames.Frame) []*frames.TranscriptionFrame {
	var out []*frames.TranscriptionFrame
	for _, f := range fs {
		switch tf := f.(type) {
		case *frames.TranscriptionFrame:
			if tf.IsFinal {
				out = append(out, tf)
			}
		case *frames.InterimTranscriptionFrame:
			out = append(out, &frames.TranscriptionFrame{Text: tf.Text, Language: tf.Language})
		}
	}
	return out
}

func TestDeepgramSTT_EncodingNormalization(t *testing.T) {
	for in, want := range map[string]string{"ulaw": "mulaw", "PCMU": "mulaw", "PCMA": "alaw", "pcm": "linear16", "linear16": "linear16", "": "linear16"} {
		s := NewSTTService(STTConfig{Encoding: in})
		if s.encoding != want {
			t.Errorf("encoding %q: got %q want %q", in, s.encoding, want)
		}
	}
	if NewSTTService(STTConfig{Encoding: "mulaw"}).SampleRate() != 8000 {
		t.Error("mulaw should default to 8 kHz")
	}
}

func TestDeepgramSTT_SettingsAndHeaderAuth(t *testing.T) {
	s := NewSTTService(STTConfig{APIKey: "secret", Model: "nova-2", Language: "en"})
	s.SetLanguage("es")
	s.SetModel("nova-3")
	u, h := s.endpoint()
	if strings.Contains(u, "secret") {
		t.Fatal("API key must not be in the URL")
	}
	if h.Get("Authorization") != "Token secret" {
		t.Fatalf("unexpected auth header %q", h.Get("Authorization"))
	}
	if !strings.Contains(u, "language=es") || !strings.Contains(u, "model=nova-3") {
		t.Fatalf("settings not applied: %s", u)
	}
}

func TestDeepgramSTT_TranscriptsAndFinalize(t *testing.T) {
	finalized := make(chan struct{}, 1)
	url := wsServer(t, func(_ *http.Request, conn *websocket.Conn) {
		sent := false
		for {
			mt, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if mt == websocket.BinaryMessage && !sent {
				sent = true
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"Results","is_final":false,"channel":{"alternatives":[{"transcript":"hel"}]}}`))
			}
			if mt == websocket.TextMessage && strings.Contains(string(data), "Finalize") {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"Results","is_final":true,"from_finalize":true,"channel":{"alternatives":[{"transcript":"hello"}]}}`))
				finalized <- struct{}{}
			}
		}
	})
	s := NewSTTService(STTConfig{APIKey: "k", BaseURL: url, SampleRate: 16000})
	_, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewUserStartedSpeakingFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
	waitFor(t, "interim", func() bool { return len(transcripts(down.frames())) == 1 })
	_ = s.QueueFrame(frames.NewUserStoppedSpeakingFrame(), frames.Downstream)
	select {
	case <-finalized:
	case <-time.After(5 * time.Second):
		t.Fatal("Finalize not sent on user stop")
	}
	waitFor(t, "final", func() bool { return len(transcripts(down.frames())) == 2 })
	ts := transcripts(down.frames())
	if ts[0].IsFinal || !ts[1].IsFinal || ts[1].Text != "hello" {
		t.Fatalf("unexpected transcripts: %+v %+v", ts[0], ts[1])
	}
	audioSeen := false
	for _, f := range down.frames() {
		if _, ok := f.(*frames.AudioFrame); ok {
			audioSeen = true
		}
	}
	if !audioSeen {
		t.Fatal("audio must pass through")
	}
}

func TestDeepgramSTT_WriteFailureDoesNotDeadlockAndReconnects(t *testing.T) {
	var connections atomic.Int32
	url := wsServer(t, func(_ *http.Request, conn *websocket.Conn) {
		if connections.Add(1) == 1 {
			_, _, _ = conn.ReadMessage()
			return
		}
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	})
	s := NewSTTService(STTConfig{APIKey: "k", BaseURL: url, SampleRate: 16000})
	_, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	for i := 0; i < 200; i++ {
		_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
	}
	waitFor(t, "audio to flow through", func() bool {
		n := 0
		for _, f := range down.frames() {
			if _, ok := f.(*frames.AudioFrame); ok {
				n++
			}
		}
		return n == 200
	})
	waitFor(t, "reconnect", func() bool { return connections.Load() >= 2 })
	_ = s.QueueFrame(frames.NewEndFrame(), frames.Downstream)
	waitFor(t, "end frame", func() bool {
		for _, f := range down.frames() {
			if _, ok := f.(*frames.EndFrame); ok {
				return true
			}
		}
		return false
	})
}

func TestDeepgramSTT_MuteDropsAudio(t *testing.T) {
	var binary atomic.Int32
	url := wsServer(t, func(_ *http.Request, conn *websocket.Conn) {
		for {
			mt, _, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if mt == websocket.BinaryMessage {
				binary.Add(1)
			}
		}
	})
	s := NewSTTService(STTConfig{APIKey: "k", BaseURL: url, SampleRate: 16000})
	_, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewSTTMuteFrame(true), frames.Downstream)
	waitFor(t, "mute", s.Muted)
	for i := 0; i < 5; i++ {
		_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
	}
	countAudio := func() int {
		n := 0
		for _, f := range down.frames() {
			if _, ok := f.(*frames.AudioFrame); ok {
				n++
			}
		}
		return n
	}
	waitFor(t, "muted audio passthrough", func() bool { return countAudio() == 5 })
	_ = s.QueueFrame(frames.NewSTTMuteFrame(false), frames.Downstream)
	waitFor(t, "unmute", func() bool { return !s.Muted() })
	_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
	waitFor(t, "unmuted audio", func() bool { return binary.Load() == 1 })
	time.Sleep(100 * time.Millisecond)
	if binary.Load() != 1 {
		t.Fatalf("muted audio was sent: %d", binary.Load())
	}
}

func TestFluxEagerEndOfTurnSwitch(t *testing.T) {
	for _, eager := range []bool{false, true} {
		t.Run(map[bool]string{false: "off", true: "on"}[eager], func(t *testing.T) {
			url := wsServer(t, func(_ *http.Request, conn *websocket.Conn) {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"Connected"}`))
				sent := false
				for {
					mt, _, err := conn.ReadMessage()
					if err != nil {
						return
					}
					if mt != websocket.BinaryMessage || sent {
						continue
					}
					sent = true
					for _, m := range []string{
						`{"type":"TurnInfo","event":"StartOfTurn","transcript":"book"}`,
						`{"type":"TurnInfo","event":"EagerEndOfTurn","transcript":"book a table"}`,
						`{"type":"TurnInfo","event":"TurnResumed","transcript":"book a table"}`,
						`{"type":"TurnInfo","event":"EagerEndOfTurn","transcript":"book a table for six"}`,
						`{"type":"TurnInfo","event":"EndOfTurn","transcript":"Book a table for six."}`,
					} {
						_ = conn.WriteMessage(websocket.TextMessage, []byte(m))
					}
				}
			})
			s := NewFluxSTTService(FluxConfig{APIKey: "k", BaseURL: url, SampleRate: 16000, EnableEagerEndOfTurn: eager, EagerMatchPolicy: user_stop.ExactMatch{}})
			_, down := wire(t, s)
			_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
			_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
			waitFor(t, "end of turn", func() bool {
				for _, f := range down.frames() {
					if _, ok := f.(*frames.ProposedUserStoppedSpeakingFrame); ok {
						return true
					}
				}
				return false
			})

			var meta *frames.ServiceMetadataFrame
			eagerFrames, cancels := 0, 0
			for _, f := range down.frames() {
				switch v := f.(type) {
				case *frames.ServiceMetadataFrame:
					meta = v
				case *frames.EagerTranscriptionFrame:
					eagerFrames++
				case *frames.UserTurnResponseCancelFrame:
					cancels++
				}
			}
			if meta == nil || meta.UserTurnStrategies == nil || len(meta.UserTurnStrategies.StopStrategies) != 1 {
				t.Fatalf("no recommended strategies: %+v", meta)
			}
			stop, isEager := meta.UserTurnStrategies.StopStrategies[0].(*user_stop.EagerUserTurnStopStrategy)
			if isEager != eager {
				t.Fatalf("eager stop strategy recommended = %v, want %v", isEager, eager)
			}
			if eager {
				if _, ok := stop.MatchPolicy().(user_stop.ExactMatch); !ok {
					t.Fatalf("match policy not passed through: %T", stop.MatchPolicy())
				}
			}
			want := map[bool][2]int{false: {0, 0}, true: {2, 1}}[eager]
			if eagerFrames != want[0] || cancels != want[1] {
				t.Fatalf("eager frames=%d cancels=%d, want %v", eagerFrames, cancels, want)
			}
		})
	}
}

func TestDeepgramSTT_EmptyFinalizeConfirmationPushesTranscriptionFinalized(t *testing.T) {
	url := wsServer(t, func(_ *http.Request, conn *websocket.Conn) {
		sent := false
		for {
			mt, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if mt == websocket.BinaryMessage && !sent {
				sent = true
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"Results","is_final":true,"channel":{"alternatives":[{"transcript":"hello"}]}}`))
			}
			if mt == websocket.TextMessage && strings.Contains(string(data), "Finalize") {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"Results","is_final":true,"from_finalize":true,"channel":{"alternatives":[{"transcript":""}]}}`))
			}
		}
	})
	s := NewSTTService(STTConfig{APIKey: "k", BaseURL: url, SampleRate: 16000})
	_, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewUserStartedSpeakingFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
	waitFor(t, "final", func() bool { return len(transcripts(down.frames())) == 1 })
	_ = s.QueueFrame(frames.NewUserStoppedSpeakingFrame(), frames.Downstream)
	waitFor(t, "finalized confirmation", func() bool {
		for _, f := range down.frames() {
			if _, ok := f.(*frames.TranscriptionFinalizedFrame); ok {
				return true
			}
		}
		return false
	})
}

func TestDeepgramSTT_RedactUsage(t *testing.T) {
	on := true
	u, _ := NewSTTService(STTConfig{APIKey: "k", RedactUsage: &on}).endpoint()
	if !strings.Contains(u, "redact_usage=true") {
		t.Fatalf("redact_usage missing: %s", u)
	}
	u, _ = NewSTTService(STTConfig{APIKey: "k"}).endpoint()
	if strings.Contains(u, "redact_usage") {
		t.Fatalf("redact_usage sent by default: %s", u)
	}
}

func TestFluxVADForceTurnEndpoint(t *testing.T) {
	forced := make(chan struct{}, 4)
	url := wsServer(t, func(_ *http.Request, conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"Connected"}`))
		turn := 0
		inTurn := false
		for {
			mt, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			switch {
			case mt == websocket.BinaryMessage && !inTurn:
				inTurn = true
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"TurnInfo","event":"StartOfTurn","transcript":""}`))
			case mt == websocket.TextMessage && strings.Contains(string(data), `"ForceEndTurn"`):
				inTurn = false
				turn++
				text := map[int]string{1: "hello there"}[turn]
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"TurnInfo","event":"EndOfTurn","trigger":"manual","transcript":"`+text+`"}`))
				forced <- struct{}{}
			}
		}
	})
	s := NewFluxSTTService(FluxConfig{APIKey: "k", BaseURL: url, SampleRate: 16000, VADForceTurnEndpoint: true})
	_, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	turn := func() {
		_ = s.QueueFrame(frames.NewVADUserStartedSpeakingFrame(0.2), frames.Downstream)
		_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
		waitFor(t, "start of turn", func() bool {
			s.mu.Lock()
			defer s.mu.Unlock()
			return s.userSpeaking
		})
		_ = s.QueueFrame(frames.NewVADUserStoppedSpeakingFrame(0), frames.Downstream)
		select {
		case <-forced:
		case <-time.After(5 * time.Second):
			t.Fatal("ForceEndTurn not sent on VAD stop")
		}
	}
	count := func() (finals, finalized, proposals int, meta *frames.ServiceMetadataFrame) {
		for _, f := range down.frames() {
			switch v := f.(type) {
			case *frames.TranscriptionFrame:
				finals++
			case *frames.TranscriptionFinalizedFrame:
				finalized++
			case *frames.ProposedUserStartedSpeakingFrame, *frames.ProposedUserStoppedSpeakingFrame:
				proposals++
			case *frames.ServiceMetadataFrame:
				meta = v
			}
		}
		return
	}
	turn()
	waitFor(t, "final transcript", func() bool { n, _, _, _ := count(); return n == 1 })
	turn()
	waitFor(t, "empty manual end of turn confirmed", func() bool { _, n, _, _ := count(); return n == 1 })
	finals, _, proposals, meta := count()
	if finals != 1 || proposals != 0 {
		t.Fatalf("finals=%d proposals=%d", finals, proposals)
	}
	if meta == nil || meta.UserTurnStrategies != nil {
		t.Fatalf("turn strategies recommended with VADForceTurnEndpoint: %+v", meta)
	}
}

func TestDeepgramSegmentedSTT_TranscribesEachSegmentOverHTTP(t *testing.T) {
	var mu sync.Mutex
	var gotQuery url.Values
	var gotAuth, gotType string
	var gotBody []byte
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		gotQuery, gotAuth, gotType, gotBody = r.URL.Query(), r.Header.Get("Authorization"), r.Header.Get("Content-Type"), body
		mu.Unlock()
		if r.URL.Path != "/v1/listen" {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(`{"results":{"channels":[{"detected_language":"es","alternatives":[{"transcript":" hola amigo "}]}]}}`))
	}))
	t.Cleanup(server.Close)
	on := true
	s := NewSegmentedSTTService(SegmentedSTTConfig{
		APIKey: "k", BaseURL: server.URL + "/", SampleRate: 16000, DetectLanguage: true,
		Keyterms: []string{"Strawgo", "Pipecat"}, RedactUsage: &on, Tags: []string{"a"},
		Extra: map[string]any{"numerals": true, "smart_format": true},
	})
	_, down := wire(t, s)
	speakSegment(t, s, down)
	waitFor(t, "transcript", func() bool { return len(transcripts(down.frames())) == 1 })
	tr := transcripts(down.frames())[0]
	if tr.Text != "hola amigo" || tr.Language != "es" {
		t.Fatalf("transcript = %q lang=%q", tr.Text, tr.Language)
	}
	mu.Lock()
	defer mu.Unlock()
	if gotAuth != "Token k" || gotType != "audio/wav" || string(gotBody[:4]) != "RIFF" {
		t.Fatalf("auth=%q type=%q body=%q", gotAuth, gotType, gotBody[:4])
	}
	for k, want := range map[string]string{"model": DefaultSegmentedModel, "language": "en", "detect_language": "true", "redact_usage": "true", "numerals": "true", "smart_format": "true", "tag": "a"} {
		if got := gotQuery[k]; len(got) != 1 || got[0] != want {
			t.Errorf("%s = %v, want %q", k, got, want)
		}
	}
	if got := gotQuery["keyterm"]; len(got) != 2 {
		t.Errorf("keyterm = %v", got)
	}
}

func TestDeepgramSegmentedSTT_ErrorCarriesCategory(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"err_code":"INVALID_AUTH","err_msg":"Invalid credentials.","request_id":"r1"}`))
	}))
	t.Cleanup(server.Close)
	s := NewSegmentedSTTService(SegmentedSTTConfig{APIKey: "bad", BaseURL: server.URL, SampleRate: 16000})
	up, down := wire(t, s)
	speakSegment(t, s, down)
	var errFrame *frames.ErrorFrame
	waitFor(t, "error", func() bool {
		for _, f := range up.frames() {
			if e, ok := f.(*frames.ErrorFrame); ok {
				errFrame = e
				return true
			}
		}
		return false
	})
	if errFrame.Category != frames.ErrorCategoryAuthentication || !strings.Contains(errFrame.Error.Error(), "INVALID_AUTH - Invalid credentials. (request_id: r1)") {
		t.Fatalf("error = %v category=%q", errFrame.Error, errFrame.Category)
	}
}

func speakSegment(t *testing.T, s processors.FrameProcessor, down *collector) {
	t.Helper()
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewVADUserStartedSpeakingFrame(0.2), frames.Downstream)
	_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
	waitFor(t, "audio forwarded", func() bool {
		for _, f := range down.frames() {
			if _, ok := f.(*frames.AudioFrame); ok {
				return true
			}
		}
		return false
	})
	_ = s.QueueFrame(frames.NewVADUserStoppedSpeakingFrame(0), frames.Downstream)
}

func TestDeepgramSegmentedSTT_DiarizedSpeakerRuns(t *testing.T) {
	var mu sync.Mutex
	var gotQuery url.Values
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		gotQuery = r.URL.Query()
		mu.Unlock()
		_, _ = w.Write([]byte(`{"results":{"channels":[{"alternatives":[{"transcript":"Hi there. Hello, who is this?","words":[
			{"word":"hi","punctuated_word":"Hi","speaker":0},{"word":"there","punctuated_word":"there.","speaker":0},
			{"word":"hello","punctuated_word":"Hello,","speaker":1},{"word":"who","punctuated_word":"who","speaker":1},
			{"word":"is","punctuated_word":"is","speaker":1},{"word":"this","punctuated_word":"this?","speaker":1}]}]}]}}`))
	}))
	t.Cleanup(server.Close)
	s := NewSegmentedSTTService(SegmentedSTTConfig{APIKey: "k", BaseURL: server.URL, SampleRate: 16000, Diarize: true})
	_, down := wire(t, s)
	speakSegment(t, s, down)
	waitFor(t, "two runs", func() bool { return len(transcripts(down.frames())) == 2 })
	var runs []*frames.TranscriptionFrame
	for _, f := range down.frames() {
		if tf, ok := f.(*frames.TranscriptionFrame); ok {
			runs = append(runs, tf)
		}
	}
	if runs[0].Text != "Hi there." || runs[1].Text != "Hello, who is this?" {
		t.Fatalf("runs = %q %q", runs[0].Text, runs[1].Text)
	}
	if runs[0].Speaker == nil || *runs[0].Speaker != (frames.TranscriptionSpeaker{Label: "0", Number: 1}) ||
		runs[1].Speaker == nil || *runs[1].Speaker != (frames.TranscriptionSpeaker{Label: "1", Number: 2}) {
		t.Fatalf("speakers = %+v %+v", runs[0].Speaker, runs[1].Speaker)
	}
	if !runs[1].Finalized || runs[0].Finalized {
		t.Fatalf("finalized = %v %v, want only the last run", runs[0].Finalized, runs[1].Finalized)
	}
	mu.Lock()
	defer mu.Unlock()
	if gotQuery.Get("diarize_model") != "latest" || gotQuery.Has("diarize") {
		t.Fatalf("diarize query = %v", gotQuery)
	}
}

func TestFluxForceEndTurnByHandConfirmsAnEmptyResult(t *testing.T) {
	url := wsServer(t, func(_ *http.Request, conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"Connected"}`))
		started := false
		for {
			mt, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if mt == websocket.BinaryMessage && !started {
				started = true
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"TurnInfo","event":"StartOfTurn","transcript":""}`))
			}
			if strings.Contains(string(data), `"ForceEndTurn"`) {
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"TurnInfo","event":"EndOfTurn","trigger":"manual","transcript":""}`))
			}
		}
	})
	s := NewFluxSTTService(FluxConfig{APIKey: "k", BaseURL: url, SampleRate: 16000})
	_, down := wire(t, s)
	_ = s.QueueFrame(frames.NewStartFrame(), frames.Downstream)
	_ = s.QueueFrame(frames.NewAudioFrame(make([]byte, 640), 16000, 1), frames.Downstream)
	waitFor(t, "start of turn", func() bool {
		s.mu.Lock()
		defer s.mu.Unlock()
		return s.userSpeaking
	})
	s.ForceEndTurn()
	waitFor(t, "finalized confirmation", func() bool {
		for _, f := range down.frames() {
			if _, ok := f.(*frames.TranscriptionFinalizedFrame); ok {
				return true
			}
		}
		return false
	})
}
