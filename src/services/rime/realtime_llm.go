package rime

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/websocket"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	"github.com/square-key-labs/strawgo-ai/src/services/realtime"
)

const (
	DefaultRealtimeEndpoint = "wss://prism.api.rime.ai/v1/realtime"
	RealtimeModel           = "prism"

	realtimeInputRate     = 16000
	realtimeOutputRate    = 24000
	realtimeAudioChunk    = 1280
	toolReportInstruction = "Continue according to the agent's instructions using this tool result. Reply or call a tool as appropriate."
)

type PrismFiller struct {
	Type         string
	Text         string
	Instructions string
}

type RealtimeTurnDetection struct {
	Eagerness             string
	EndOfTurnTimeoutMs    int
	EndOfTurnMinSilenceMs *int
	InterruptMinWords     int
	InterruptPhrases      []string
	AcknowledgmentPhrases []string
}

type RealtimeConfig struct {
	APIKey                   string
	Endpoint                 string
	RequestID                string
	SystemInstruction        string
	Voice                    string
	Tools                    llm.Tools
	ToolFillers              map[string]PrismFiller
	NoInterruptOnSpeech      bool
	Speed                    float64
	TurnDetection            RealtimeTurnDetection
	Truncation               string
	TruncationRetentionRatio float64
	FunctionTimeout          time.Duration
	Backoff                  realtime.Backoff
	Dialer                   *websocket.Dialer
}

type prismOutput struct {
	id    string
	start time.Time
	bytes int
}

type prismResponse struct {
	id      string
	calls   map[string]bool
	results int
	done    bool
	run     bool
}

type RealtimeLLMService struct {
	*processors.BaseProcessor

	cfg    RealtimeConfig
	socket *realtime.Socket
	out    *realtime.Output
	fns    *realtime.Functions

	mu              sync.Mutex
	instructions    string
	tools           llm.Tools
	interrupt       bool
	setupEventID    string
	configured      bool
	inputReady      bool
	llmCtx          *llm.Context
	historySent     bool
	opened          bool
	replyOwed       bool
	contentAwaiting bool
	latest          string
	responses       map[string]*prismResponse
	callResponse    map[string]string
	current         *prismOutput

	resampleBuf []byte
}

func NewRealtimeLLMService(config RealtimeConfig) *RealtimeLLMService {
	if config.Endpoint == "" {
		config.Endpoint = DefaultRealtimeEndpoint
	}
	if config.Dialer == nil {
		config.Dialer = websocket.DefaultDialer
	}
	s := &RealtimeLLMService{
		cfg:          config,
		instructions: config.SystemInstruction,
		tools:        config.Tools,
		interrupt:    !config.NoInterruptOnSpeech,
		responses:    make(map[string]*prismResponse),
		callResponse: make(map[string]string),
	}
	s.BaseProcessor = processors.NewBaseProcessor("RimeRealtime", s)
	s.out = realtime.NewOutput(s, RealtimeModel, 1)
	s.fns = realtime.NewFunctions(s)
	s.fns.SetTimeout(config.FunctionTimeout)
	s.socket = realtime.NewSocket(realtime.SocketConfig{
		Name:         "RimeRealtime",
		Dial:         s.dial,
		OnMessage:    s.onMessage,
		OnDisconnect: s.onDisconnect,
		OnFatal: func(err error) {
			_ = s.PushError("Rime Realtime connection lost", err, true)
		},
		Backoff: config.Backoff,
	})
	return s
}

func (s *RealtimeLLMService) RegisterFunction(name string, handler llm.FunctionHandler, opts ...llm.FunctionOptions) {
	s.fns.Register(name, handler, opts...)
}

func (s *RealtimeLLMService) UnregisterFunction(name string) { s.fns.Unregister(name) }

func (s *RealtimeLLMService) HasFunction(name string) bool { return s.fns.Has(name) }

func (s *RealtimeLLMService) Stop() error {
	s.shutdown()
	err := s.BaseProcessor.Stop()
	s.fns.Wait()
	return err
}

func (s *RealtimeLLMService) shutdown() {
	s.fns.Cancel(false)
	s.socket.Stop()
	s.out.Interrupt()
}

func (s *RealtimeLLMService) dial(ctx context.Context) (*websocket.Conn, error) {
	h := http.Header{}
	h.Set("Authorization", "Bearer "+s.cfg.APIKey)
	if s.cfg.RequestID != "" {
		h.Set("x-request-id", s.cfg.RequestID)
	}
	conn, _, err := s.cfg.Dialer.DialContext(ctx, s.cfg.Endpoint, h)
	if err != nil {
		return nil, fmt.Errorf("rime realtime dial: %w", err)
	}
	return conn, nil
}

func (s *RealtimeLLMService) onDisconnect(error) {
	s.out.Interrupt()
	s.mu.Lock()
	s.configured, s.inputReady, s.historySent = false, false, false
	s.current, s.latest = nil, ""
	s.responses = make(map[string]*prismResponse)
	s.callResponse = make(map[string]string)
	s.mu.Unlock()
}

func (s *RealtimeLLMService) HandleFrame(ctx context.Context, frame frames.Frame, direction frames.FrameDirection) error {
	switch f := frame.(type) {
	case *frames.StartFrame:
		s.socket.Start(s.Context())
		_ = s.PushFrame(frames.NewLLMServiceMetadataFrame(s.Name(), true), frames.Upstream)
	case *frames.ServiceSwitcherRequestMetadataFrame:
		if f.Service != nil && f.Service.Name() == s.Name() {
			_ = s.PushFrame(frames.NewLLMServiceMetadataFrame(s.Name(), true), frames.Upstream)
		}
	case *frames.EndFrame, *frames.CancelFrame:
		s.shutdown()
	case *frames.InterruptionFrame:
		s.handleInterruption()
	case *frames.AudioFrame:
		s.sendAudio(f)
		return nil
	case *frames.LLMContextFrame:
		if f.Context != nil {
			s.handleContext(f.Context, direction)
		}
		return nil
	case *frames.LLMMessagesAppendFrame:
		s.appendMessages(f.Messages)
	case *frames.LLMSetToolsFrame:
		s.mu.Lock()
		s.tools = f.Tools
		s.mu.Unlock()
		s.request("session.update", map[string]any{"session": map[string]any{"tools": s.toolSettings(f.Tools)}})
	case *frames.LLMUpdateSettingsFrame:
		if f.Service == nil || f.Service.Name() == s.Name() {
			s.updateSettings(f.Delta)
			return nil
		}
	case *frames.FunctionCallResultFrame:
		s.deliverResult(f.ToolCallID, realtime.ResultString(f.Result, nil), f.RunLLM)
	}
	return s.PushFrame(frame, direction)
}

func (s *RealtimeLLMService) request(kind string, body map[string]any) string {
	id := "evt_" + strings.ReplaceAll(uuid.NewString(), "-", "")
	msg := make(map[string]any, len(body)+2)
	for k, v := range body {
		msg[k] = v
	}
	msg["type"], msg["event_id"] = kind, id
	if err := s.socket.WriteJSON(msg); err != nil && err != realtime.ErrNotConnected {
		logger.Warn("[RimeRealtime] send %s failed: %v", kind, err)
	}
	return id
}

func (s *RealtimeLLMService) sessionSettings() map[string]any {
	s.mu.Lock()
	instructions, tools, interrupt := s.instructions, s.tools, s.interrupt
	if tools.Empty() && s.llmCtx != nil {
		tools = s.llmCtx.Tools()
	}
	s.mu.Unlock()
	td := s.cfg.TurnDetection
	turn := map[string]any{"interrupt_response": interrupt}
	if td.Eagerness != "" {
		turn["eagerness"] = td.Eagerness
	}
	if td.EndOfTurnTimeoutMs != 0 {
		turn["prism_end_of_turn_timeout_ms"] = td.EndOfTurnTimeoutMs
	}
	if td.EndOfTurnMinSilenceMs != nil {
		turn["end_of_turn_min_silence_ms"] = *td.EndOfTurnMinSilenceMs
	}
	interruptionRules(turn, td.InterruptMinWords, td.InterruptPhrases, td.AcknowledgmentPhrases)
	settings := map[string]any{
		"modalities":         []string{"text", "audio"},
		"input_audio_format": "pcm16",
		"turn_detection":     turn,
		"tools":              s.toolSettings(tools),
	}
	if s.cfg.Voice != "" {
		settings["voice"] = s.cfg.Voice
	}
	if instructions != "" {
		settings["instructions"] = instructions
	}
	if s.cfg.Speed != 0 {
		settings["speed"] = s.cfg.Speed
	}
	if t := truncationSetting(s.cfg.Truncation, s.cfg.TruncationRetentionRatio); t != nil {
		settings["truncation"] = t
	}
	return settings
}

func interruptionRules(turn map[string]any, minWords int, phrases, acknowledgments []string) {
	if minWords != 0 {
		turn["interrupt_min_words"] = minWords
	}
	if phrases != nil {
		turn["interrupt_phrases"] = phrases
	}
	if acknowledgments != nil {
		turn["acknowledgment_phrases"] = acknowledgments
	}
}

func truncationSetting(mode string, ratio float64) any {
	if ratio > 0 {
		return map[string]any{"type": "retention_ratio", "retention_ratio": ratio}
	}
	if mode != "" {
		return mode
	}
	return nil
}

func (s *RealtimeLLMService) toolSettings(tools llm.Tools) []map[string]any {
	out := make([]map[string]any, 0, len(tools.Functions))
	for _, f := range tools.Functions {
		tool := map[string]any{
			"type":     "function",
			"function": map[string]any{"name": f.Name, "description": f.Description, "parameters": f.JSONSchema()},
		}
		if filler, ok := s.cfg.ToolFillers[f.Name]; ok {
			fs := map[string]any{"type": filler.Type}
			if filler.Text != "" {
				fs["text"] = filler.Text
			}
			if filler.Instructions != "" {
				fs["instructions"] = filler.Instructions
			}
			tool["prism_filler"] = fs
		}
		out = append(out, tool)
	}
	return out
}

func (s *RealtimeLLMService) updateSettings(delta llm.Settings) {
	session := map[string]any{}
	turn := map[string]any{}
	if delta.SystemInstruction != "" {
		s.mu.Lock()
		s.instructions = delta.SystemInstruction
		s.mu.Unlock()
		session["instructions"] = delta.SystemInstruction
	}
	for key, value := range delta.Extra {
		switch key {
		case "voice", "speed", "truncation":
			session[key] = value
		case "interrupt_on_speech":
			if on, ok := value.(bool); ok {
				s.mu.Lock()
				s.interrupt = on
				s.mu.Unlock()
				turn["interrupt_response"] = on
			}
		case "interrupt_min_words", "interrupt_phrases", "acknowledgment_phrases":
			turn[key] = value
		}
	}
	if len(turn) > 0 {
		session["turn_detection"] = turn
	}
	if len(session) > 0 {
		s.request("session.update", map[string]any{"session": session})
	}
}

func (s *RealtimeLLMService) sendAudio(f *frames.AudioFrame) {
	s.mu.Lock()
	configured := s.configured
	s.mu.Unlock()
	if len(f.Data) == 0 || !configured {
		return
	}
	data := f.Data
	if f.SampleRate != 0 && f.SampleRate != realtimeInputRate {
		s.resampleBuf = realtime.AppendResamplePCM16(s.resampleBuf[:0], f.Data, f.SampleRate, realtimeInputRate)
		data = s.resampleBuf
	}
	for off := 0; off < len(data); off += realtimeAudioChunk {
		end := min(off+realtimeAudioChunk, len(data))
		if err := s.socket.WriteBase64(`{"type":"input_audio_buffer.append","audio":"`, data[off:end], `"}`); err != nil {
			if err != realtime.ErrNotConnected {
				logger.Debug("[RimeRealtime] audio send failed: %v", err)
			}
			return
		}
	}
}

func (s *RealtimeLLMService) handleContext(c *llm.Context, direction frames.FrameDirection) {
	s.mu.Lock()
	first := s.llmCtx == nil
	s.llmCtx = c
	answer := !first && direction == frames.Upstream && s.contentAwaiting
	if answer {
		s.contentAwaiting = false
	}
	s.mu.Unlock()
	if first {
		s.seedHistory()
		return
	}
	for _, m := range c.Snapshot().Messages {
		if r, ok := m.ToolResult(); ok {
			no := false
			s.deliverResult(r.ToolCallID, r.Content, &no)
		}
	}
	if answer {
		s.requestReply(nil)
	}
}

func (s *RealtimeLLMService) seedHistory() {
	s.mu.Lock()
	if !s.configured || s.historySent || s.llmCtx == nil {
		s.mu.Unlock()
		return
	}
	s.historySent = true
	reply := !s.opened
	s.opened = true
	msgs := s.llmCtx.Snapshot().Messages
	s.mu.Unlock()
	for _, item := range historyItems(msgs, true) {
		s.request("conversation.item.create", map[string]any{"item": item})
	}
	if reply {
		s.requestReply(nil)
	}
}

func (s *RealtimeLLMService) appendMessages(msgs []llm.Message) {
	s.mu.Lock()
	ready := s.historySent
	s.mu.Unlock()
	if !ready {
		return
	}
	items := historyItems(msgs, false)
	for _, item := range items {
		s.request("conversation.item.create", map[string]any{"item": item})
	}
	if len(items) > 0 {
		s.mu.Lock()
		s.contentAwaiting = true
		s.mu.Unlock()
	}
}

func historyItems(msgs []llm.Message, complete bool) []map[string]any {
	answered := map[string]bool{}
	if complete {
		for _, m := range msgs {
			if r, ok := m.ToolResult(); ok {
				answered[r.ToolCallID] = true
			}
		}
	}
	var items []map[string]any
	for _, m := range msgs {
		if r, ok := m.ToolResult(); ok {
			items = append(items, map[string]any{"type": "function_call_output", "call_id": r.ToolCallID, "output": r.Content})
			continue
		}
		role := string(m.Role)
		if m.Role == llm.RoleSystem || m.Role == llm.RoleDeveloper {
			role = "system"
		}
		if text := m.Text(); text != "" {
			items = append(items, map[string]any{"type": "message", "role": role, "text": text})
		}
		for _, c := range m.ToolCalls() {
			if complete && !answered[c.ID] {
				continue
			}
			args := string(c.Arguments)
			if args == "" {
				args = "{}"
			}
			items = append(items, map[string]any{"type": "function_call", "call_id": c.ID, "name": c.Name, "arguments": args})
		}
	}
	return items
}

func (s *RealtimeLLMService) requestReply(body map[string]any) {
	s.mu.Lock()
	if !s.configured || !s.inputReady {
		s.replyOwed = true
		s.mu.Unlock()
		return
	}
	s.inputReady = false
	s.replyOwed = false
	s.mu.Unlock()
	if body == nil {
		body = map[string]any{"metadata": map[string]any{"prism_cause": "proactive"}}
	}
	s.out.MarkRequest()
	s.request("response.create", map[string]any{"response": body})
}

func (s *RealtimeLLMService) handleInterruption() {
	s.fns.Cancel(true)
	s.mu.Lock()
	var active []string
	for id, r := range s.responses {
		if !r.done {
			active = append(active, id)
		}
	}
	item := s.current
	s.current = nil
	s.replyOwed = false
	s.contentAwaiting = false
	s.mu.Unlock()
	for _, id := range active {
		s.request("response.cancel", map[string]any{"response_id": id})
	}
	s.truncate(item)
	s.out.Interrupt()
}

func (s *RealtimeLLMService) truncate(item *prismOutput) {
	if item == nil || item.id == "" {
		return
	}
	audioMs := item.bytes / (realtimeOutputRate * 2 / 1000)
	if elapsed := int(time.Since(item.start) / time.Millisecond); elapsed < audioMs {
		audioMs = elapsed
	}
	s.request("conversation.item.truncate", map[string]any{"item_id": item.id, "content_index": 0, "audio_end_ms": audioMs})
}

func (s *RealtimeLLMService) deliverResult(callID, output string, runLLM *bool) {
	s.mu.Lock()
	respID, open := s.callResponse[callID]
	if !open {
		s.mu.Unlock()
		return
	}
	delete(s.callResponse, callID)
	r := s.responses[respID]
	if r != nil {
		r.results++
		if runLLM == nil || *runLLM {
			r.run = true
		}
	}
	s.mu.Unlock()
	s.request("conversation.item.create", map[string]any{"item": map[string]any{"type": "function_call_output", "call_id": callID, "output": output}})
	s.maybeContinue(respID, callID)
}

func (s *RealtimeLLMService) maybeContinue(respID, callID string) {
	s.mu.Lock()
	r := s.responses[respID]
	if r == nil || !r.done || r.results < len(r.calls) || !r.run {
		s.mu.Unlock()
		return
	}
	delete(s.responses, respID)
	superseded := s.latest != respID
	s.mu.Unlock()
	if superseded {
		s.requestReply(map[string]any{
			"metadata":          map[string]any{"prism_cause": "proactive"},
			"prism_instruction": toolReportInstruction,
			"prism_call_id":     callID,
		})
		return
	}
	s.out.MarkRequest()
	s.request("response.create", map[string]any{"response": map[string]any{"metadata": map[string]any{
		"prism_cause":              "tool_continuation",
		"prism_parent_response_id": respID,
	}}})
}

type prismEvent struct {
	Type         string  `json:"type"`
	RequestID    string  `json:"prism_request_event_id"`
	Delta        string  `json:"delta"`
	Transcript   string  `json:"transcript"`
	ItemID       string  `json:"item_id"`
	ResponseID   string  `json:"response_id"`
	CallID       string  `json:"call_id"`
	Name         string  `json:"name"`
	Arguments    string  `json:"arguments"`
	IdleTimeoutS float64 `json:"idle_timeout_s"`
	Item         *struct {
		Type string `json:"type"`
		ID   string `json:"id"`
	} `json:"item"`
	Response *struct {
		ID            string `json:"id"`
		Status        string `json:"status"`
		StatusDetails *struct {
			Reason string `json:"reason"`
		} `json:"status_details"`
		Usage *struct {
			InputTokens  int `json:"input_tokens"`
			OutputTokens int `json:"output_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	} `json:"response"`
	Error *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
		Scope   string `json:"scope"`
	} `json:"error"`
}

func (s *RealtimeLLMService) onMessage(data []byte) {
	var ev prismEvent
	if err := json.Unmarshal(data, &ev); err != nil {
		logger.Warn("[RimeRealtime] invalid event: %v", err)
		return
	}
	switch ev.Type {
	case "session.created":
		s.socket.MarkReady()
		id := s.request("session.update", map[string]any{"session": s.sessionSettings()})
		s.mu.Lock()
		s.setupEventID = id
		s.mu.Unlock()
	case "session.updated":
		s.mu.Lock()
		setup := ev.RequestID != "" && ev.RequestID == s.setupEventID
		if setup {
			s.configured = true
		}
		s.mu.Unlock()
		if setup {
			s.seedHistory()
		}
	case "prism.typed_input.ready":
		s.mu.Lock()
		s.inputReady = true
		owed := s.replyOwed
		s.mu.Unlock()
		if owed {
			s.requestReply(nil)
		}
	case "input_audio_buffer.speech_started":
		s.mu.Lock()
		s.inputReady = false
		interrupt := s.interrupt
		item := s.current
		if interrupt {
			s.current = nil
		}
		s.mu.Unlock()
		wasSpeaking := s.out.Speaking()
		if interrupt {
			s.truncate(item)
			s.out.Interrupt()
		}
		s.broadcast(func() frames.Frame { return frames.NewUserStartedSpeakingFrame() })
		if interrupt && wasSpeaking && s.InterruptionsAllowed() {
			_ = s.BroadcastInterruption(s.Context())
		}
	case "input_audio_buffer.speech_stopped":
		s.out.MarkRequest()
		s.broadcast(func() frames.Frame { return frames.NewUserStoppedSpeakingFrame() })
	case "conversation.item.input_audio_transcription.delta":
		if ev.Delta != "" {
			_ = s.PushFrame(frames.NewInterimTranscriptionFrame(ev.Delta, ""), frames.Upstream)
		}
	case "conversation.item.input_audio_transcription.completed":
		if t := strings.TrimSpace(ev.Transcript); t != "" {
			_ = s.PushFrame(frames.NewTranscriptionFrame(t, true), frames.Upstream)
		}
	case "response.created":
		if ev.Response == nil {
			return
		}
		s.mu.Lock()
		s.inputReady = false
		s.replyOwed = false
		s.contentAwaiting = false
		s.latest = ev.Response.ID
		s.responses[ev.Response.ID] = &prismResponse{id: ev.Response.ID, calls: map[string]bool{}}
		s.mu.Unlock()
		s.out.BeginResponse()
	case "response.output_item.added":
		if ev.Item == nil || ev.Item.Type != "message" {
			return
		}
		s.mu.Lock()
		s.current = &prismOutput{id: ev.Item.ID, start: time.Now()}
		s.mu.Unlock()
	case "response.audio.delta":
		audio, err := base64.StdEncoding.DecodeString(ev.Delta)
		if err != nil || len(audio) == 0 {
			return
		}
		s.mu.Lock()
		if s.current == nil || s.current.id != ev.ItemID {
			s.current = &prismOutput{id: ev.ItemID, start: time.Now()}
		}
		s.current.bytes += len(audio)
		s.mu.Unlock()
		s.out.Audio(audio, realtimeOutputRate, "linear16")
	case "response.text.delta":
		s.out.Text(ev.Delta, true)
	case "response.function_call_arguments.done":
		s.handleFunctionCall(ev)
	case "response.done":
		s.handleResponseDone(ev)
	case "session.idle_timeout":
		_ = s.PushError("Rime Realtime session closed after going idle", fmt.Errorf("idle for %gs", ev.IdleTimeoutS), true)
	case "error":
		s.handleError(ev)
	}
}

func (s *RealtimeLLMService) broadcast(build func() frames.Frame) {
	if err := s.BroadcastFrame(nil, build); err != nil {
		logger.Debug("[RimeRealtime] broadcast failed: %v", err)
	}
}

func (s *RealtimeLLMService) handleFunctionCall(ev prismEvent) {
	if ev.CallID == "" {
		return
	}
	s.mu.Lock()
	r := s.responses[ev.ResponseID]
	if r == nil || r.calls[ev.CallID] {
		s.mu.Unlock()
		return
	}
	r.calls[ev.CallID] = true
	s.callResponse[ev.CallID] = ev.ResponseID
	c := s.llmCtx
	s.mu.Unlock()
	args := []byte(ev.Arguments)
	if strings.TrimSpace(ev.Arguments) == "" {
		args = []byte("{}")
	}
	s.fns.Dispatch(c, []llm.ToolCall{{ID: ev.CallID, Name: ev.Name, Arguments: args}}, func(o realtime.Outcome) {
		if o.Cancelled {
			no := false
			s.deliverResult(o.Call.ID, "CANCELLED", &no)
			return
		}
		s.deliverResult(o.Call.ID, realtime.ResultString(o.Value, o.Err), o.RunLLM)
	})
}

func (s *RealtimeLLMService) handleResponseDone(ev prismEvent) {
	if ev.Response == nil {
		return
	}
	var usage *llm.Usage
	if u := ev.Response.Usage; u != nil {
		usage = &llm.Usage{PromptTokens: u.InputTokens, CompletionTokens: u.OutputTokens, TotalTokens: u.TotalTokens}
	}
	s.out.End(usage)
	s.mu.Lock()
	r := s.responses[ev.Response.ID]
	var last string
	if r != nil {
		r.done = true
		if len(r.calls) == 0 {
			delete(s.responses, ev.Response.ID)
		}
		for id := range r.calls {
			last = id
		}
	}
	s.mu.Unlock()
	if ev.Response.Status == "failed" {
		reason := ""
		if d := ev.Response.StatusDetails; d != nil {
			reason = d.Reason
		}
		_ = s.PushError("Rime Realtime response failed", fmt.Errorf("%s", reason), false)
	}
	if r != nil && len(r.calls) > 0 {
		s.maybeContinue(ev.Response.ID, last)
	}
}

func (s *RealtimeLLMService) handleError(ev prismEvent) {
	if ev.Error == nil {
		return
	}
	switch ev.Error.Code {
	case "typed_turn_busy", "instructions_busy", "proactive_unavailable":
		s.mu.Lock()
		s.inputReady = false
		s.replyOwed = true
		s.mu.Unlock()
		return
	case "tool_continuation_unavailable":
		s.requestReply(map[string]any{
			"metadata":          map[string]any{"prism_cause": "proactive"},
			"prism_instruction": toolReportInstruction,
		})
		return
	}
	err := fmt.Errorf("%s: %s", ev.Error.Code, ev.Error.Message)
	_ = s.PushError("Rime Realtime API error", err, ev.Error.Scope == "session")
}
