package llmservice

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strconv"
	"sync"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
)

type Extension interface {
	Order() int
}

type InstructionExtension interface {
	Extension
	SystemInstruction() string
}

type BuiltinTool struct {
	Schema  llm.FunctionSchema
	Handler llm.FunctionHandler
	Options llm.FunctionOptions
}

type ToolExtension interface {
	Extension
	BuiltinTools(registered map[string]llm.FunctionOptions) []BuiltinTool
}

type FrameWatcher interface {
	Extension
	ProcessFrame(frame frames.Frame, direction frames.FrameDirection)
}

type PushFilter interface {
	Extension
	FilterPushFrame(frame frames.Frame, direction frames.FrameDirection) []frames.Frame
}

type CallFilter interface {
	Extension
	FilterFunctionCalls(calls []llm.ToolCall) []llm.ToolCall
}

type RequestObserver interface {
	Extension
	ObserveRequest(snapshot llm.Snapshot)
}

type Stopper interface {
	Extension
	Stop()
}

type Host interface {
	Push(frame frames.Frame, direction frames.FrameDirection)
	RunCalls(c *llm.Context, calls []llm.ToolCall)
	Queue(frame frames.Frame, direction frames.FrameDirection)
	CancelInference(c *llm.Context) bool
}

type Attacher interface {
	Extension
	Attach(host Host)
}

var (
	ErrExtensionAttached = errors.New("llmservice: the extension is attached to another service")
	owners               sync.Map
)

func (s *Service) AddExtension(ext Extension) error {
	if ext == nil {
		return errors.New("llmservice: nil extension")
	}
	if !reflect.TypeOf(ext).Comparable() {
		return fmt.Errorf("llmservice: extension %T must be comparable; attach a pointer", ext)
	}
	if owner, taken := owners.LoadOrStore(ext, s); taken {
		if owner == s {
			return fmt.Errorf("llmservice: extension %T is already attached", ext)
		}
		return ErrExtensionAttached
	}
	s.attach(ext)
	return nil
}

func (s *Service) attach(ext Extension) {
	s.mu.Lock()
	exts := append(slices.Clone(s.exts()), ext)
	slices.SortStableFunc(exts, func(a, b Extension) int { return a.Order() - b.Order() })
	s.extensions.Store(&exts)
	s.mu.Unlock()
	if a, ok := ext.(Attacher); ok {
		a.Attach(host{s: s, ext: ext})
	}
	s.syncTools()
}

func (s *Service) releaseExtensions() {
	for _, ext := range s.exts() {
		if st, ok := ext.(Stopper); ok {
			st.Stop()
		}
		owners.CompareAndDelete(ext, s)
	}
}

func (s *Service) Extensions() []Extension {
	return slices.Clone(s.exts())
}

func (s *Service) exts() []Extension {
	if p := s.extensions.Load(); p != nil {
		return *p
	}
	return nil
}

func (s *Service) outside(ext Extension) []Extension {
	exts := s.exts()
	if i := slices.Index(exts, ext); i >= 0 {
		return exts[i+1:]
	}
	return nil
}

func (s *Service) watch(frame frames.Frame, direction frames.FrameDirection) {
	exts := s.exts()
	for i := len(exts) - 1; i >= 0; i-- {
		if w, ok := exts[i].(FrameWatcher); ok {
			w.ProcessFrame(frame, direction)
		}
	}
}

func (s *Service) PushFrame(frame frames.Frame, direction frames.FrameDirection) error {
	return s.pushThrough(frame, direction, s.exts())
}

func (s *Service) BroadcastFrame(ctx context.Context, build func() frames.Frame) error {
	if build == nil {
		return errors.New("frame constructor cannot be nil")
	}
	down, up := build(), build()
	if down == nil || up == nil {
		return errors.New("frame constructor returned nil frame")
	}
	if d, ok := down.(siblingSetter); ok {
		d.SetBroadcastSiblingID(strconv.FormatUint(up.ID(), 10))
	}
	if u, ok := up.(siblingSetter); ok {
		u.SetBroadcastSiblingID(strconv.FormatUint(down.ID(), 10))
	}
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	if err := s.PushFrame(down, frames.Downstream); err != nil {
		return err
	}
	return s.PushFrame(up, frames.Upstream)
}

type siblingSetter interface {
	SetBroadcastSiblingID(id string)
}

func (s *Service) PushErrorFrame(errorFrame *frames.ErrorFrame) error {
	s.ownErrors.Store(errorFrame, struct{}{})
	defer s.ownErrors.Delete(errorFrame)
	return s.PushFrame(errorFrame, frames.Upstream)
}

func (s *Service) PushInterruptionTaskFrame() error {
	return s.PushFrame(frames.NewInterruptionTaskFrame(), frames.Upstream)
}

func (s *Service) isOwnError(ef *frames.ErrorFrame) bool {
	_, own := s.ownErrors.Load(ef)
	return own
}

func (s *Service) pushThrough(frame frames.Frame, direction frames.FrameDirection, exts []Extension) error {
	out := []frames.Frame{frame}
	for _, ext := range exts {
		f, ok := ext.(PushFilter)
		if !ok {
			continue
		}
		var next []frames.Frame
		for _, fr := range out {
			next = append(next, f.FilterPushFrame(fr, direction)...)
		}
		out = next
	}
	own := false
	if ef, ok := frame.(*frames.ErrorFrame); ok && direction == frames.Upstream {
		own = s.isOwnError(ef)
	}
	var err error
	for _, fr := range out {
		if ef, ok := fr.(*frames.ErrorFrame); ok && direction == frames.Upstream && own {
			err = errors.Join(err, s.BaseProcessor.PushErrorFrame(ef))
			continue
		}
		err = errors.Join(err, s.BaseProcessor.PushFrame(fr, direction))
	}
	return err
}

func filterCalls(calls []llm.ToolCall, exts []Extension) []llm.ToolCall {
	for _, ext := range exts {
		if f, ok := ext.(CallFilter); ok && len(calls) > 0 {
			calls = f.FilterFunctionCalls(calls)
		}
	}
	return calls
}

func (s *Service) syncTools() []BuiltinTool {
	s.mu.RLock()
	registered := make(map[string]llm.FunctionOptions, len(s.functions))
	for name, reg := range s.functions {
		registered[name] = reg.options
	}
	s.mu.RUnlock()
	exts := s.exts()

	var tools []BuiltinTool
	handlers := make(map[string]registration)
	for _, ext := range exts {
		t, ok := ext.(ToolExtension)
		if !ok {
			continue
		}
		for _, tool := range t.BuiltinTools(registered) {
			name := tool.Schema.Name
			tools = slices.DeleteFunc(tools, func(b BuiltinTool) bool { return b.Schema.Name == name })
			tools = append(tools, tool)
			if tool.Handler != nil {
				handlers[name] = registration{handler: tool.Handler, options: tool.Options}
				registered[name] = tool.Options
			}
		}
	}
	s.mu.Lock()
	s.extTools = handlers
	s.mu.Unlock()
	return tools
}

func (s *Service) instructions() []string {
	var out []string
	for _, ext := range s.exts() {
		if i, ok := ext.(InstructionExtension); ok {
			out = append(out, i.SystemInstruction())
		}
	}
	return out
}

func (s *Service) observe(snapshot llm.Snapshot) {
	for _, ext := range s.exts() {
		if o, ok := ext.(RequestObserver); ok {
			o.ObserveRequest(snapshot)
		}
	}
}

type host struct {
	s   *Service
	ext Extension
}

func (h host) Push(frame frames.Frame, direction frames.FrameDirection) {
	if err := h.s.pushThrough(frame, direction, h.s.outside(h.ext)); err != nil {
		logger.Error("[%s] extension push failed: %v", h.s.Name(), err)
	}
}

func (h host) RunCalls(c *llm.Context, calls []llm.ToolCall) {
	if calls = filterCalls(calls, h.s.outside(h.ext)); len(calls) > 0 {
		h.s.dispatchCalls(c, calls)
	}
}

func (h host) Queue(frame frames.Frame, direction frames.FrameDirection) {
	if err := h.s.QueueFrame(frame, direction); err != nil {
		logger.Error("[%s] extension queue failed: %v", h.s.Name(), err)
	}
}

func (h host) CancelInference(c *llm.Context) bool {
	return h.s.cancelInference(c)
}
