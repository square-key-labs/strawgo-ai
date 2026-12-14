package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/audio/resample"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/reconnect"
	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

const (
	DefaultRealtimeTTSURL             = "wss://api.openai.com/v1/realtime"
	DefaultRealtimeTTSModel           = "gpt-realtime-2.1-mini"
	DefaultRealtimeTTSVoice           = "marin"
	DefaultRealtimeTTSReasoningEffort = "minimal"
	RealtimeTTSInstructions           = "You are a text-to-speech engine. Read the user's message aloud exactly as written, " +
		"word for word, in the language it is written in. Do not answer it, comment on it, " +
		"translate it, or add or leave out any words."
	ttsReasoningEffortField = "reasoning_effort"
	responseCancelNotActive = "response_cancel_not_active"
)

type RealtimeTTSConfig struct {
	APIKey          string
	BaseURL         string
	Model           string
	Voice           string
	Instructions    string
	Speed           float64
	ReasoningEffort string
	SampleRate      int
}

type rtSentence struct {
	seq        uint64
	id         string
	contextID  string
	responseID string
	done       bool
	buffered   [][]byte
	rs         *resample.Resampler
}

type rtContext struct {
	order   []*rtSentence
	flushed bool
}

type RealtimeTTSService struct {
	*tts.Base
	apiKey  string
	baseURL string
	session atomic.Pointer[reconnect.Session]

	mu        sync.Mutex
	sink      tts.Sink
	contexts  map[string]*rtContext
	pending   map[string]*rtSentence
	responses map[string]*rtSentence
	model     string
	speed     float64
	seq       uint64
}

func NewRealtimeTTSService(config RealtimeTTSConfig) *RealtimeTTSService {
	settings := frames.TTSSettings{Model: config.Model, Voice: config.Voice}
	if settings.Model == "" {
		settings.Model = DefaultRealtimeTTSModel
	}
	if settings.Voice == "" {
		settings.Voice = DefaultRealtimeTTSVoice
	}
	if config.Speed > 0 {
		speed := config.Speed
		settings.Speed = &speed
	}
	effort := config.ReasoningEffort
	if effort == "" {
		effort = DefaultRealtimeTTSReasoningEffort
	}
	settings.Extra = map[string]any{ttsReasoningEffortField: effort}
	if config.Instructions != "" {
		settings.Extra[ttsInstructionsField] = config.Instructions
	}
	baseURL := config.BaseURL
	if baseURL == "" {
		baseURL = DefaultRealtimeTTSURL
	}
	s := &RealtimeTTSService{
		apiKey:    config.APIKey,
		baseURL:   baseURL,
		contexts:  make(map[string]*rtContext),
		pending:   make(map[string]*rtSentence),
		responses: make(map[string]*rtSentence),
	}
	s.Base = tts.NewStreaming("OpenAIRealtimeTTS", s, tts.Options{Settings: settings, SampleRate: config.SampleRate})
	return s
}

func isReasoningModel(model string) bool {
	return model == "gpt-realtime-2" || strings.HasPrefix(model, "gpt-realtime-2.") || strings.HasPrefix(model, "gpt-realtime-2-")
}

func speedOf(settings frames.TTSSettings) float64 {
	if settings.Speed != nil {
		return *settings.Speed
	}
	return 1.0
}

func (s *RealtimeTTSService) endpoint() (string, http.Header) {
	header := http.Header{}
	header.Set("Authorization", "Bearer "+s.apiKey)
	return s.baseURL + "?model=" + url.QueryEscape(s.Settings().Model), header
}

func (s *RealtimeTTSService) sessionUpdate() map[string]any {
	return map[string]any{
		"type":     "session.update",
		"event_id": tts.NewContextID(),
		"session": map[string]any{
			"type":              "realtime",
			"output_modalities": []string{"audio"},
			"instructions":      RealtimeTTSInstructions,
			"audio": map[string]any{
				"input": map[string]any{"turn_detection": nil},
				"output": map[string]any{
					"format": map[string]any{"type": "audio/pcm", "rate": TTSNativeSampleRate},
					"speed":  speedOf(s.Settings()),
				},
			},
		},
	}
}

func (s *RealtimeTTSService) Connect(ctx context.Context, sink tts.Sink) error {
	settings := s.Settings()
	s.mu.Lock()
	s.sink = sink
	s.model = settings.Model
	s.speed = speedOf(settings)
	s.mu.Unlock()
	session := reconnect.New(reconnect.Config{
		Name:     "OpenAIRealtimeTTS",
		Endpoint: s.endpoint,
		OnOpen: func(w reconnect.Writer) error {
			data, err := json.Marshal(s.sessionUpdate())
			if err != nil {
				return err
			}
			return w.WriteMessage(websocket.TextMessage, data)
		},
		OnMessage:    func(_ int, data []byte) { s.onMessage(data) },
		OnDisconnect: func(error) { s.abandonAll() },
		OnError:      sink.Error,
		PingInterval: 20 * time.Second,
	})
	s.session.Store(session)
	session.Start(ctx)
	return nil
}

func (s *RealtimeTTSService) Disconnect(graceful bool) {
	if session := s.session.Load(); session != nil {
		session.Close(graceful)
	}
}

func (s *RealtimeTTSService) send(v any) error {
	session := s.session.Load()
	if session == nil {
		return errors.New("openai realtime TTS not connected")
	}
	return session.SendJSON(v)
}

func (s *RealtimeTTSService) ApplySettings(settings frames.TTSSettings) error {
	s.mu.Lock()
	modelChanged := settings.Model != s.model
	speedChanged := speedOf(settings) != s.speed
	s.model, s.speed = settings.Model, speedOf(settings)
	s.mu.Unlock()
	session := s.session.Load()
	if session == nil {
		return nil
	}
	if modelChanged {
		s.abandonAll()
		session.Reconnect()
		return nil
	}
	if speedChanged {
		return s.send(s.sessionUpdate())
	}
	return nil
}

func (s *RealtimeTTSService) responseCreate(sentenceID, contextID, text string) map[string]any {
	settings := s.Settings()
	instructions := RealtimeTTSInstructions
	if v, ok := settings.Extra[ttsInstructionsField].(string); ok && v != "" {
		instructions += "\n\nDelivery instructions: " + v
	}
	response := map[string]any{
		"conversation":      "none",
		"output_modalities": []string{"audio"},
		"instructions":      instructions,
		"audio":             map[string]any{"output": map[string]any{"voice": settings.Voice}},
		"input": []any{map[string]any{
			"type":    "message",
			"role":    "user",
			"content": []any{map[string]any{"type": "input_text", "text": text}},
		}},
		"metadata": map[string]string{"context_id": contextID, "sentence_id": sentenceID},
	}
	if effort, ok := settings.Extra[ttsReasoningEffortField].(string); ok && effort != "" && isReasoningModel(settings.Model) {
		response["reasoning"] = map[string]any{"effort": effort}
	}
	return map[string]any{"type": "response.create", "event_id": sentenceID, "response": response}
}

func (s *RealtimeTTSService) Speak(contextID, text string) error {
	sentence := &rtSentence{id: tts.NewContextID(), contextID: contextID}
	if rate := s.SampleRate(); rate != TTSNativeSampleRate {
		if rs, err := resample.New(TTSNativeSampleRate, rate); err == nil {
			sentence.rs = rs
		}
	}
	s.mu.Lock()
	c := s.contexts[contextID]
	if c == nil {
		c = &rtContext{}
		s.contexts[contextID] = c
	}
	s.seq++
	sentence.seq = s.seq
	c.order = append(c.order, sentence)
	s.pending[sentence.id] = sentence
	s.mu.Unlock()
	if err := s.send(s.responseCreate(sentence.id, contextID, text)); err != nil {
		s.mu.Lock()
		s.finishLocked(sentence)
		s.mu.Unlock()
		return err
	}
	return nil
}

func (s *RealtimeTTSService) Flush(contextID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	c := s.contexts[contextID]
	if c == nil {
		s.sink.Done(contextID)
		return nil
	}
	c.flushed = true
	s.advanceLocked(contextID, c)
	return nil
}

func (s *RealtimeTTSService) Cancel(contextID string) error {
	s.mu.Lock()
	c := s.contexts[contextID]
	delete(s.contexts, contextID)
	var cancel []string
	if c != nil {
		for _, sentence := range c.order {
			delete(s.pending, sentence.id)
			if sentence.responseID != "" && !sentence.done {
				delete(s.responses, sentence.responseID)
				cancel = append(cancel, sentence.responseID)
			}
		}
	}
	s.mu.Unlock()
	var errs []error
	for _, id := range cancel {
		errs = append(errs, s.cancelResponse(id))
	}
	return errors.Join(errs...)
}

func (s *RealtimeTTSService) cancelResponse(responseID string) error {
	return s.send(map[string]string{"type": "response.cancel", "event_id": tts.NewContextID(), "response_id": responseID})
}

func (s *RealtimeTTSService) abandonAll() {
	s.mu.Lock()
	defer s.mu.Unlock()
	clear(s.pending)
	clear(s.responses)
	for id, c := range s.contexts {
		c.order = nil
		if c.flushed {
			delete(s.contexts, id)
			s.sink.Done(id)
		}
	}
}

func (s *RealtimeTTSService) emitLocked(sentence *rtSentence, data []byte) {
	if sentence.rs != nil {
		data = sentence.rs.ProcessBytes(nil, data)
	}
	if len(data) == 0 {
		return
	}
	c := s.contexts[sentence.contextID]
	if c != nil && len(c.order) > 0 && c.order[0] == sentence {
		s.sink.Audio(sentence.contextID, data)
		return
	}
	sentence.buffered = append(sentence.buffered, data)
}

func (s *RealtimeTTSService) finishLocked(sentence *rtSentence) {
	if sentence.done {
		return
	}
	sentence.done = true
	delete(s.pending, sentence.id)
	if sentence.responseID != "" {
		delete(s.responses, sentence.responseID)
	}
	if sentence.rs != nil {
		var tail []byte
		for _, v := range sentence.rs.Flush(nil) {
			tail = append(tail, byte(v), byte(uint16(v)>>8))
		}
		sentence.rs = nil
		s.emitLocked(sentence, tail)
	}
	if c := s.contexts[sentence.contextID]; c != nil {
		s.advanceLocked(sentence.contextID, c)
	}
}

func (s *RealtimeTTSService) advanceLocked(contextID string, c *rtContext) {
	for len(c.order) > 0 && c.order[0].done {
		c.order = c.order[1:]
		if len(c.order) == 0 {
			break
		}
		next := c.order[0]
		for _, data := range next.buffered {
			s.sink.Audio(contextID, data)
		}
		next.buffered = nil
	}
	if len(c.order) == 0 && c.flushed {
		delete(s.contexts, contextID)
		s.sink.Done(contextID)
	}
}

type rtEvent struct {
	Type       string `json:"type"`
	ResponseID string `json:"response_id"`
	Delta      string `json:"delta"`
	Response   struct {
		ID            string            `json:"id"`
		Status        string            `json:"status"`
		StatusDetails json.RawMessage   `json:"status_details"`
		Metadata      map[string]string `json:"metadata"`
	} `json:"response"`
	Error struct {
		Type    string `json:"type"`
		Code    string `json:"code"`
		Message string `json:"message"`
		EventID string `json:"event_id"`
	} `json:"error"`
}

func (s *RealtimeTTSService) onMessage(data []byte) {
	var evt rtEvent
	if err := json.Unmarshal(data, &evt); err != nil {
		return
	}
	switch evt.Type {
	case "response.created":
		s.onResponseCreated(evt)
	case "response.output_audio.delta":
		s.onAudioDelta(evt)
	case "response.done":
		s.onResponseDone(evt)
	case "error":
		s.onError(evt)
	}
}

func (s *RealtimeTTSService) onResponseCreated(evt rtEvent) {
	id := evt.Response.ID
	if id == "" {
		return
	}
	s.mu.Lock()
	sentence := s.pending[evt.Response.Metadata["sentence_id"]]
	if sentence != nil {
		delete(s.pending, sentence.id)
		sentence.responseID = id
		s.responses[id] = sentence
	}
	s.mu.Unlock()
	if sentence == nil {
		_ = s.cancelResponse(id)
	}
}

func (s *RealtimeTTSService) onAudioDelta(evt rtEvent) {
	if evt.Delta == "" {
		return
	}
	audio, err := base64.StdEncoding.DecodeString(evt.Delta)
	if err != nil {
		s.sink.Error(err, false)
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if sentence := s.responses[evt.ResponseID]; sentence != nil {
		s.emitLocked(sentence, audio)
	}
}

func (s *RealtimeTTSService) onResponseDone(evt rtEvent) {
	s.mu.Lock()
	defer s.mu.Unlock()
	sentence := s.responses[evt.Response.ID]
	if sentence == nil {
		return
	}
	if evt.Response.Status == "failed" || evt.Response.Status == "incomplete" {
		s.sink.Error(fmt.Errorf("openai realtime TTS response %s: %s", evt.Response.Status, evt.Response.StatusDetails), false)
	}
	s.finishLocked(sentence)
}

func (s *RealtimeTTSService) onError(evt rtEvent) {
	if evt.Error.Code == responseCancelNotActive {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sink.Error(fmt.Errorf("openai realtime TTS error [%s]: %s", evt.Error.Code, evt.Error.Message), false)
	sentence := s.pending[evt.Error.EventID]
	if evt.Error.EventID == "" {
		for _, p := range s.pending {
			if sentence == nil || p.seq < sentence.seq {
				sentence = p
			}
		}
	}
	if sentence != nil {
		s.finishLocked(sentence)
	}
}
