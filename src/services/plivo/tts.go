package plivo

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/services/httpclient"
	"github.com/square-key-labs/strawgo-ai/src/services/reconnect"
	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

const (
	DefaultURL     = "wss://api.plivo.com"
	DefaultHTTPURL = "https://api.plivo.com"
	DefaultModel   = "koyal-v1"
	DefaultVoice   = "lC7qzMoRE7SSjaNCVeff"
)

var englishRegions = map[string]string{"en-au": "en-AU", "en-gb": "en-GB", "en-in": "en-IN", "en-us": "en-US"}

func Language(code string) string {
	normalized := strings.ReplaceAll(code, "_", "-")
	if region, ok := englishRegions[strings.ToLower(normalized)]; ok {
		return region
	}
	if i := strings.Index(normalized, "-"); i > 0 {
		return strings.ToLower(normalized[:i])
	}
	return strings.ToLower(normalized)
}

type TTSConfig struct {
	AuthID                    string
	AuthToken                 string
	URL                       string
	ClientRef                 string
	Model                     string
	VoiceID                   string
	Language                  string
	Speed                     float64
	Volume                    float64
	PronunciationDictionaryID string
	Seed                      *int64
	Continuation              *bool
	TextNormalization         *bool
	SampleRate                int
	AggregateSentences        bool
	HTTPClient                *http.Client
}

func settings(config TTSConfig) frames.TTSSettings {
	s := frames.TTSSettings{Model: config.Model, Voice: config.VoiceID, Language: config.Language, Extra: map[string]any{}}
	if s.Model == "" {
		s.Model = DefaultModel
	}
	if s.Voice == "" {
		s.Voice = DefaultVoice
	}
	if config.Speed > 0 {
		speed := config.Speed
		s.Speed = &speed
	}
	if config.Volume > 0 {
		s.Extra["volume"] = config.Volume
	}
	if config.PronunciationDictionaryID != "" {
		s.Extra["pronunciation_dictionary_id"] = config.PronunciationDictionaryID
	}
	if config.Seed != nil {
		s.Extra["seed"] = *config.Seed
	}
	if config.Continuation != nil {
		s.Extra["continuation"] = *config.Continuation
	}
	if config.TextNormalization != nil {
		s.Extra["text_normalization"] = *config.TextNormalization
	}
	return s
}

func requestFields(settings frames.TTSSettings, sampleRate int, streaming bool) map[string]any {
	fields := map[string]any{
		"model_id":      settings.Model,
		"voice_id":      settings.Voice,
		"output_format": map[string]any{"container": "raw", "encoding": "pcm_s16le", "sample_rate": sampleRate},
	}
	if settings.Language != "" {
		fields["language"] = Language(settings.Language)
	}
	if settings.Speed != nil && *settings.Speed > 0 {
		fields["pace"] = *settings.Speed
	}
	for k, v := range settings.Extra {
		if v != nil {
			fields[k] = v
		}
	}
	if streaming {
		fields["timestamps"] = true
	}
	return fields
}

func headers(authID, authToken, clientRef string) http.Header {
	h := http.Header{}
	h.Set("Authorization", "Basic "+base64.StdEncoding.EncodeToString([]byte(authID+":"+authToken)))
	if clientRef != "" {
		h.Set("client-ref", clientRef)
	}
	return h
}

type TTSService struct {
	*tts.Base
	url       string
	header    http.Header
	sentences bool
	log       *logger.Logger
	session   atomic.Pointer[reconnect.Session]

	mu     sync.Mutex
	opened map[string]bool
}

func NewTTSService(config TTSConfig) *TTSService {
	base := config.URL
	if base == "" {
		base = DefaultURL
	}
	s := &TTSService{
		url:       strings.TrimRight(base, "/") + "/v1/Account/" + config.AuthID + "/TTS/Realtime",
		header:    headers(config.AuthID, config.AuthToken, config.ClientRef),
		sentences: config.AggregateSentences,
		log:       logger.WithPrefix("PlivoTTS"),
		opened:    make(map[string]bool),
	}
	aggregation := tts.AggregateTokens
	if config.AggregateSentences {
		aggregation = tts.AggregateSentences
	}
	s.Base = tts.NewStreaming("PlivoTTS", s, tts.Options{
		Settings:       settings(config),
		SampleRate:     config.SampleRate,
		Aggregation:    aggregation,
		WordTimestamps: true,
	})
	return s
}

func (s *TTSService) Connect(ctx context.Context, sink tts.Sink) error {
	session := reconnect.New(reconnect.Config{
		Name:         "PlivoTTS",
		Endpoint:     func() (string, http.Header) { return s.url, s.header.Clone() },
		OnDisconnect: func(error) { s.endOpened(sink) },
		OnMessage:    func(kind int, data []byte) { s.onMessage(sink, kind, data) },
		OnError:      sink.Error,
		PingInterval: 20 * time.Second,
	})
	s.session.Store(session)
	session.Start(ctx)
	return nil
}

func (s *TTSService) Disconnect(graceful bool) {
	if session := s.session.Load(); session != nil {
		session.Close(graceful)
	}
}

func (s *TTSService) endOpened(sink tts.Sink) {
	s.mu.Lock()
	ids := make([]string, 0, len(s.opened))
	for id := range s.opened {
		ids = append(ids, id)
	}
	clear(s.opened)
	s.mu.Unlock()
	for _, id := range ids {
		sink.Done(id)
	}
}

func (s *TTSService) send(v any) error {
	session := s.session.Load()
	if session == nil {
		return errors.New("plivo not connected")
	}
	return session.SendJSON(v)
}

func (s *TTSService) Speak(contextID, text string) error {
	if s.sentences && !strings.HasSuffix(text, " ") {
		text += " "
	}
	msg := map[string]any{"type": "text", "context_id": contextID, "text": text, "finish": false}
	s.mu.Lock()
	first := !s.opened[contextID]
	s.opened[contextID] = true
	s.mu.Unlock()
	if first {
		for k, v := range requestFields(s.Settings(), s.SampleRate(), true) {
			msg[k] = v
		}
	}
	if err := s.send(msg); err != nil {
		if first {
			s.mu.Lock()
			delete(s.opened, contextID)
			s.mu.Unlock()
		}
		return err
	}
	if s.sentences {
		return s.send(map[string]string{"type": "flush", "context_id": contextID})
	}
	return nil
}

func (s *TTSService) Flush(contextID string) error {
	s.mu.Lock()
	opened := s.opened[contextID]
	s.mu.Unlock()
	if !opened {
		return errors.New("plivo context was never opened")
	}
	return s.send(map[string]any{"type": "text", "context_id": contextID, "finish": true})
}

func (s *TTSService) Cancel(contextID string) error {
	s.mu.Lock()
	delete(s.opened, contextID)
	s.mu.Unlock()
	return s.send(map[string]string{"type": "cancel", "context_id": contextID})
}

type event struct {
	Type       string    `json:"type"`
	ContextID  string    `json:"context_id"`
	Code       any       `json:"code"`
	Message    string    `json:"message"`
	APIID      string    `json:"api_id"`
	Chars      []string  `json:"chars"`
	StartMs    []float64 `json:"start_ms"`
	DurationMs []float64 `json:"duration_ms"`
}

func (s *TTSService) onMessage(sink tts.Sink, kind int, data []byte) {
	if kind == websocket.BinaryMessage {
		if len(data) < 2 {
			return
		}
		end := 2 + int(binary.LittleEndian.Uint16(data[:2]))
		if end > len(data) {
			return
		}
		sink.Audio(string(data[2:end]), data[end:])
		return
	}
	var evt event
	if err := json.Unmarshal(data, &evt); err != nil {
		return
	}
	if evt.Type == "warning" {
		s.log.Warn("Plivo warning %v: %s", evt.Code, evt.Message)
		return
	}
	if evt.ContextID != "" {
		s.mu.Lock()
		opened := s.opened[evt.ContextID]
		s.mu.Unlock()
		if !opened {
			return
		}
	}
	switch evt.Type {
	case "timestamps":
		if words := wordTimes(evt); len(words) > 0 {
			sink.Words(evt.ContextID, words)
		}
	case "done":
		s.mu.Lock()
		delete(s.opened, evt.ContextID)
		s.mu.Unlock()
		sink.Done(evt.ContextID)
	case "error":
		sink.Error(fmt.Errorf("plivo error %v: %s (API ID %s)", evt.Code, evt.Message, evt.APIID), false)
		if evt.ContextID != "" {
			s.mu.Lock()
			delete(s.opened, evt.ContextID)
			s.mu.Unlock()
			sink.Done(evt.ContextID)
		}
	}
}

func ms(v float64) time.Duration {
	return time.Duration(v * float64(time.Millisecond))
}

func wordTimes(evt event) []tts.Word {
	if len(evt.StartMs) != len(evt.Chars) || len(evt.DurationMs) != len(evt.Chars) {
		return nil
	}
	var words []tts.Word
	var current strings.Builder
	first, last := -1, -1
	flush := func() {
		if first >= 0 {
			words = append(words, tts.Word{Text: current.String(), Start: ms(evt.StartMs[first]), End: ms(evt.StartMs[last] + evt.DurationMs[last])})
		}
		current.Reset()
		first, last = -1, -1
	}
	for i, c := range evt.Chars {
		if strings.TrimSpace(c) == "" {
			flush()
			continue
		}
		if first < 0 {
			first = i
		}
		last = i
		current.WriteString(c)
	}
	flush()
	return words
}

type HTTPTTSService struct {
	*tts.Base
	url    string
	header http.Header
	client *http.Client
}

func NewHTTPTTSService(config TTSConfig) *HTTPTTSService {
	base := config.URL
	if base == "" {
		base = DefaultHTTPURL
	}
	client := config.HTTPClient
	if client == nil {
		client = httpclient.Default()
	}
	s := &HTTPTTSService{
		url:    strings.TrimRight(base, "/") + "/v1/Account/" + config.AuthID + "/TTS",
		header: headers(config.AuthID, config.AuthToken, config.ClientRef),
		client: client,
	}
	s.Base = tts.NewHTTP("PlivoHTTPTTS", s, tts.Options{Settings: settings(config), SampleRate: config.SampleRate})
	return s
}

func (s *HTTPTTSService) Synthesize(ctx context.Context, req tts.Request) (io.ReadCloser, error) {
	body := requestFields(req.Settings, req.SampleRate, false)
	body["text"] = req.Text
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, s.url, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	httpReq.Header = s.header.Clone()
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := s.client.Do(httpReq)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		return nil, fmt.Errorf("plivo error (status %d, API ID %s): %s", resp.StatusCode, resp.Header.Get("api-id"), strings.TrimSpace(string(msg)))
	}
	return resp.Body, nil
}
