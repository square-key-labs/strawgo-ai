package rime

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"reflect"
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
	id     string
	resp   string
	start  time.Time
	bytes  int
	closed bool
}

type prismResponse struct {
	id      string
	calls   map[string]bool
	results int
	done    bool
	run     bool
	stopped bool
}

type prismCall struct {
	call      llm.ToolCall
	respID    string
	delivered bool
	output    string
	run       bool
}

type prismRequest struct {
	kind    string
	body    map[string]any
	callID  string
	target  string
	settled bool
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
	runtime         map[string]any
	runtimeTurn     map[string]any
	setupEventID    string
	configured      bool
	inputReady      bool
	llmCtx          *llm.Context
	historySent     bool
	opened          bool
	replyOwed       bool
	owedBody        map[string]any
	contentAwaiting bool
	latest          string
	responses       map[string]*prismResponse
	calls           map[string]*prismCall
	pending         map[string]*prismRequest
	transcripts     map[string]string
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
		runtime:      make(map[string]any),
		runtimeTurn:  make(map[string]any),
		responses:    make(map[string]*prismResponse),
		calls:        make(map[string]*prismCall),
		pending:      make(map[string]*prismRequest),
		transcripts:  make(map[string]string),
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
	s.contentAwaiting = false
	s.current, s.latest = nil, ""
	s.responses = make(map[string]*prismResponse)
	s.pending = make(map[string]*prismRequest)
	s.transcripts = make(map[string]string)
	for _, c := range s.calls {
		c.respID = ""
	}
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
	case *frames.BotStoppedSpeakingFrame:
		s.mu.Lock()
		if s.current != nil && s.current.closed {
			s.current = nil
		}
		s.mu.Unlock()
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

func newEventID() string {
	return "evt_" + strings.ReplaceAll(uuid.NewString(), "-", "")
}

func (s *RealtimeLLMService) request(kind string, body map[string]any) string {
	id := newEventID()
	s.send(kind, id, body)
	return id
}

func (s *RealtimeLLMService) send(kind, id string, body map[string]any) {
	msg := make(map[string]any, len(body)+2)
	for k, v := range body {
		msg[k] = v
	}
	msg["type"], msg["event_id"] = kind, id
	if err := s.socket.WriteJSON(msg); err != nil && err != realtime.ErrNotConnected {
		logger.Warn("[RimeRealtime] send %s failed: %v", kind, err)
	}
}

func (s *RealtimeLLMService) sessionSettings() map[string]any {
	s.mu.Lock()
	instructions, tools, interrupt := s.instructions, s.tools, s.interrupt
	runtime, runtimeTurn := maps.Clone(s.runtime), maps.Clone(s.runtimeTurn)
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
	maps.Copy(turn, runtimeTurn)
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
	maps.Copy(settings, runtime)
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
	s.mu.Lock()
	if delta.SystemInstruction != "" {
		s.instructions = delta.SystemInstruction
		session["instructions"] = delta.SystemInstruction
	}
	for key, value := range delta.Extra {
		switch key {
		case "voice", "speed", "truncation":
			session[key] = value
			s.runtime[key] = value
		case "interrupt_on_speech":
			if on, ok := value.(bool); ok {
				s.interrupt = on
				turn["interrupt_response"] = on
			}
		case "interrupt_min_words", "interrupt_phrases", "acknowledgment_phrases":
			turn[key] = value
			s.runtimeTurn[key] = value
		}
	}
	s.mu.Unlock()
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
	tools := c.Tools()
	newTools := !tools.Empty() && !reflect.DeepEqual(tools, s.tools)
	if newTools {
		s.tools = tools
	}
	s.mu.Unlock()
	if newTools {
		s.request("session.update", map[string]any{"session": map[string]any{"tools": s.toolSettings(tools)}})
	}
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
	var settled []*prismCall
	for id, c := range s.calls {
		if c.respID == "" && c.delivered {
			delete(s.calls, id)
			settled = append(settled, c)
		}
	}
	s.mu.Unlock()
	replayed := map[string]bool{}
	for _, item := range historyItems(msgs, true) {
		if item["type"] == "function_call_output" {
			replayed[item["call_id"].(string)] = true
		}
		s.request("conversation.item.create", map[string]any{"item": item})
	}
	for _, c := range settled {
		s.reportOrphan(c, !replayed[c.call.ID])
	}
	if reply {
		s.requestReply(nil)
	}
}

func (s *RealtimeLLMService) reportOrphan(c *prismCall, send bool) {
	if send {
		args := string(c.call.Arguments)
		if args == "" {
			args = "{}"
		}
		s.request("conversation.item.create", map[string]any{"item": map[string]any{"type": "function_call", "call_id": c.call.ID, "name": c.call.Name, "arguments": args}})
		s.request("conversation.item.create", map[string]any{"item": map[string]any{"type": "function_call_output", "call_id": c.call.ID, "output": c.output}})
	}
	if c.run {
		s.requestReply(map[string]any{
			"metadata":          map[string]any{"prism_cause": "proactive"},
			"prism_instruction": toolReportInstruction,
		})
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
	if body == nil {
		body = s.owedBody
	}
	if !s.configured || !s.inputReady {
		s.replyOwed = true
		s.owedBody = body
		s.mu.Unlock()
		return
	}
	s.inputReady = false
	s.replyOwed = false
	s.owedBody = nil
	s.mu.Unlock()
	if body == nil {
		body = map[string]any{"metadata": map[string]any{"prism_cause": "proactive"}}
	}
	s.createResponse(body, "")
}

func (s *RealtimeLLMService) createResponse(body map[string]any, callID string) {
	s.out.MarkRequest()
	id := newEventID()
	s.mu.Lock()
	s.pending[id] = &prismRequest{kind: "response.create", body: body, callID: callID}
	s.mu.Unlock()
	s.send("response.create", id, map[string]any{"response": body})
}

func reportBody(callID string) map[string]any {
	return map[string]any{
		"metadata":          map[string]any{"prism_cause": "proactive"},
		"prism_instruction": toolReportInstruction,
		"prism_call_id":     callID,
	}
}

func (s *RealtimeLLMService) handleInterruption() {
	s.fns.Cancel(true)
	s.mu.Lock()
	active := s.stopResponsesLocked()
	item := s.current
	s.current = nil
	s.replyOwed = false
	s.owedBody = nil
	s.contentAwaiting = false
	cancels := make([]string, len(active))
	for i, target := range active {
		cancels[i] = newEventID()
		s.pending[cancels[i]] = &prismRequest{kind: "response.cancel", target: target}
	}
	s.mu.Unlock()
	for i, target := range active {
		s.send("response.cancel", cancels[i], map[string]any{"response_id": target})
	}
	s.truncate(item)
	s.out.Interrupt()
}

func (s *RealtimeLLMService) stopResponsesLocked() []string {
	var active []string
	for id, r := range s.responses {
		if r.stopped {
			continue
		}
		r.stopped = true
		if !r.done {
			active = append(active, id)
		}
	}
	return active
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
	run := runLLM == nil || *runLLM
	s.mu.Lock()
	c, open := s.calls[callID]
	if !open || c.delivered {
		s.mu.Unlock()
		return
	}
	c.delivered, c.output, c.run = true, output, run
	if c.respID == "" {
		ready := s.historySent
		if ready {
			delete(s.calls, callID)
		}
		s.mu.Unlock()
		if ready {
			s.reportOrphan(c, true)
		}
		return
	}
	delete(s.calls, callID)
	respID := c.respID
	s.mu.Unlock()
	s.request("conversation.item.create", map[string]any{"item": map[string]any{"type": "function_call_output", "call_id": callID, "output": output}})
	s.mu.Lock()
	if r := s.responses[respID]; r != nil {
		r.results++
		if run {
			r.run = true
		}
	}
	s.mu.Unlock()
	s.maybeContinue(respID, callID)
}

func (s *RealtimeLLMService) maybeContinue(respID, callID string) {
	s.mu.Lock()
	r := s.responses[respID]
	if r == nil || !r.done || r.results < len(r.calls) {
		s.mu.Unlock()
		return
	}
	delete(s.responses, respID)
	superseded := r.stopped || s.latest != respID
	s.mu.Unlock()
	if !r.run {
		return
	}
	if superseded {
		s.requestReply(reportBody(callID))
		return
	}
	s.createResponse(map[string]any{"metadata": map[string]any{
		"prism_cause":              "tool_continuation",
		"prism_parent_response_id": respID,
	}}, callID)
}

type prismEvent struct {
	Type         string  `json:"type"`
	RequestID    string  `json:"prism_request_event_id"`
	Delta        string  `json:"delta"`
	Transcript   *string `json:"transcript"`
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
	Error *prismError `json:"error"`
}

type prismError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Scope   string `json:"scope"`
	Owner   *struct {
		EventID string   `json:"event_id"`
		CallIDs []string `json:"call_ids"`
	} `json:"owner"`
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
		s.latest = ""
		interrupt := s.interrupt
		item := s.current
		if interrupt {
			s.current = nil
			s.stopResponsesLocked()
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
		s.mu.Lock()
		text := s.transcripts[ev.ItemID] + ev.Delta
		if ev.Transcript != nil {
			text = *ev.Transcript
		}
		if len(s.transcripts) < 128 || s.transcripts[ev.ItemID] != "" {
			s.transcripts[ev.ItemID] = text
		}
		s.mu.Unlock()
		if text != "" {
			_ = s.PushFrame(frames.NewInterimTranscriptionFrame(text, ""), frames.Upstream)
		}
	case "conversation.item.input_audio_transcription.completed":
		s.mu.Lock()
		delete(s.transcripts, ev.ItemID)
		s.mu.Unlock()
		if ev.Transcript == nil {
			return
		}
		if t := strings.TrimSpace(*ev.Transcript); t != "" {
			_ = s.PushFrame(frames.NewTranscriptionFrame(t, true), frames.Upstream)
		}
	case "conversation.item.input_audio_transcription.failed":
		s.mu.Lock()
		delete(s.transcripts, ev.ItemID)
		s.mu.Unlock()
		if ev.Error != nil {
			_ = s.PushError("Rime Realtime transcription failed", fmt.Errorf("%s: %s", ev.Error.Code, ev.Error.Message), false)
		}
	case "response.created":
		if ev.Response == nil {
			return
		}
		s.mu.Lock()
		s.inputReady = false
		s.replyOwed = false
		s.owedBody = nil
		s.contentAwaiting = false
		s.latest = ev.Response.ID
		delete(s.pending, ev.RequestID)
		for id, p := range s.pending {
			if p.settled {
				delete(s.pending, id)
			}
		}
		s.responses[ev.Response.ID] = &prismResponse{id: ev.Response.ID, calls: map[string]bool{}}
		s.mu.Unlock()
		s.out.BeginResponse()
	case "response.output_item.added":
		if ev.Item == nil || ev.Item.Type != "message" {
			return
		}
		s.mu.Lock()
		if s.live(ev.ResponseID) {
			s.current = &prismOutput{id: ev.Item.ID, resp: ev.ResponseID, start: time.Now()}
		}
		s.mu.Unlock()
	case "response.audio.delta":
		audio, err := base64.StdEncoding.DecodeString(ev.Delta)
		if err != nil || len(audio) == 0 {
			return
		}
		s.mu.Lock()
		live := s.live(ev.ResponseID)
		if live {
			if s.current == nil || s.current.id != ev.ItemID {
				s.current = &prismOutput{id: ev.ItemID, resp: ev.ResponseID, start: time.Now()}
			}
			s.current.bytes += len(audio)
		}
		s.mu.Unlock()
		if live {
			s.out.Audio(audio, realtimeOutputRate, "linear16")
		}
	case "response.text.delta":
		s.mu.Lock()
		live := s.live(ev.ResponseID)
		s.mu.Unlock()
		if live {
			s.out.Text(ev.Delta, true)
		}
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
	args := []byte(ev.Arguments)
	if strings.TrimSpace(ev.Arguments) == "" {
		args = []byte("{}")
	}
	call := llm.ToolCall{ID: ev.CallID, Name: ev.Name, Arguments: args}
	s.mu.Lock()
	r := s.responses[ev.ResponseID]
	if r == nil || r.stopped || r.calls[ev.CallID] {
		s.mu.Unlock()
		return
	}
	r.calls[ev.CallID] = true
	s.calls[ev.CallID] = &prismCall{call: call, respID: ev.ResponseID}
	c := s.llmCtx
	s.mu.Unlock()
	s.fns.Dispatch(c, []llm.ToolCall{call}, func(o realtime.Outcome) {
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
	s.mu.Lock()
	live := s.live(ev.Response.ID)
	if s.current != nil && s.current.resp == ev.Response.ID {
		s.current.closed = true
	}
	for _, p := range s.pending {
		if p.kind == "response.cancel" && p.target == ev.Response.ID {
			p.settled = true
		}
	}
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
	if live {
		s.out.End(usage)
	}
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

func (s *RealtimeLLMService) live(respID string) bool {
	r := s.responses[respID]
	return r != nil && !r.stopped
}

func (s *RealtimeLLMService) handleError(ev prismEvent) {
	e := ev.Error
	if e == nil {
		return
	}
	err := fmt.Errorf("%s: %s", e.Code, e.Message)
	if e.Owner == nil || e.Owner.EventID == "" {
		if e.Scope != "session" && e.Code == "tool_result_timeout" && e.Owner != nil && s.callsRunning(e.Owner.CallIDs) {
			logger.Debug("[RimeRealtime] %v", err)
			return
		}
		_ = s.PushError("Rime Realtime API error", err, e.Scope == "session")
		return
	}
	s.mu.Lock()
	p := s.pending[e.Owner.EventID]
	delete(s.pending, e.Owner.EventID)
	s.mu.Unlock()
	if p != nil && p.settled && e.Scope != "session" {
		return
	}
	if p != nil && p.kind == "response.create" && e.Scope == "event" {
		switch e.Code {
		case "typed_turn_busy", "instructions_busy", "proactive_unavailable":
			s.mu.Lock()
			s.inputReady = false
			s.replyOwed = true
			if s.owedBody == nil {
				s.owedBody = p.body
			}
			s.mu.Unlock()
			return
		case "tool_continuation_unavailable":
			s.requestReply(reportBody(p.callID))
			return
		}
	}
	_ = s.PushError("Rime Realtime API error", err, e.Scope != "event")
}

func (s *RealtimeLLMService) callsRunning(ids []string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, id := range ids {
		if c, ok := s.calls[id]; ok && !c.delivered {
			return true
		}
	}
	return false
}
