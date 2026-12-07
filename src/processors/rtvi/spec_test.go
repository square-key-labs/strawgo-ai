package rtvi

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
)

type asyncAPI struct {
	Info struct {
		Version string `json:"version"`
	} `json:"info"`
	Operations map[string]struct {
		Messages []struct {
			Ref string `json:"$ref"`
		} `json:"messages"`
	} `json:"operations"`
	Components struct {
		Messages map[string]struct {
			Name    string         `json:"name"`
			Payload map[string]any `json:"payload"`
		} `json:"messages"`
		Schemas map[string]map[string]any `json:"schemas"`
	} `json:"components"`
}

func loadSpec(t *testing.T) (*asyncAPI, map[string]map[string]any) {
	t.Helper()
	raw, err := os.ReadFile("testdata/2.4.0/rtvi.asyncapi.json")
	if err != nil {
		t.Fatal(err)
	}
	var spec asyncAPI
	if err := json.Unmarshal(raw, &spec); err != nil {
		t.Fatal(err)
	}
	server := map[string]map[string]any{}
	for _, m := range spec.Operations["sendServerMessages"].Messages {
		msg := spec.Components.Messages[path.Base(m.Ref)]
		server[msg.Name] = msg.Payload
	}
	return &spec, server
}

func (s *asyncAPI) resolve(schema map[string]any) map[string]any {
	for {
		ref, ok := schema["$ref"].(string)
		if !ok {
			return schema
		}
		schema = s.Components.Schemas[path.Base(ref)]
	}
}

func (s *asyncAPI) check(where string, value any, schema map[string]any) []string {
	schema = s.resolve(schema)
	var problems []string
	if all, ok := schema["allOf"].([]any); ok {
		for _, sub := range all {
			problems = append(problems, s.check(where, value, sub.(map[string]any))...)
		}
	}
	if alts, ok := schema["anyOf"].([]any); ok {
		var first []string
		for i, sub := range alts {
			p := s.check(where, value, sub.(map[string]any))
			if len(p) == 0 {
				first = nil
				break
			}
			if i == 0 {
				first = p
			}
		}
		problems = append(problems, first...)
	}
	if typ, ok := schema["type"].(string); ok && !matchesType(value, typ) {
		return append(problems, fmt.Sprintf("%s: %T is not %s", where, value, typ))
	}
	if c, ok := schema["const"]; ok && value != c {
		problems = append(problems, fmt.Sprintf("%s: %v, want %v", where, value, c))
	}
	if enum, ok := schema["enum"].([]any); ok {
		found := false
		for _, e := range enum {
			found = found || e == value
		}
		if !found {
			problems = append(problems, fmt.Sprintf("%s: %v is not one of %v", where, value, enum))
		}
	}
	switch v := value.(type) {
	case map[string]any:
		props, _ := schema["properties"].(map[string]any)
		extra := schema["additionalProperties"]
		for _, k := range sortedKeys(v) {
			sub, known := props[k].(map[string]any)
			if !known {
				if props != nil && extra != true {
					problems = append(problems, fmt.Sprintf("%s: field %q is not in the spec", where, k))
				}
				continue
			}
			problems = append(problems, s.check(where+"."+k, v[k], sub)...)
		}
		required, _ := schema["required"].([]any)
		for _, r := range required {
			if _, ok := v[r.(string)]; !ok {
				problems = append(problems, fmt.Sprintf("%s: required field %q is missing", where, r))
			}
		}
	case []any:
		if items, ok := schema["items"].(map[string]any); ok {
			for i, item := range v {
				problems = append(problems, s.check(fmt.Sprintf("%s[%d]", where, i), item, items)...)
			}
		}
	}
	return problems
}

func matchesType(v any, typ string) bool {
	switch typ {
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "string":
		_, ok := v.(string)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "number":
		_, ok := v.(float64)
		return ok
	case "integer":
		f, ok := v.(float64)
		return ok && f == math.Trunc(f)
	case "null":
		return v == nil
	}
	return true
}

func sortedKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func everyServerMessage(t *testing.T) []map[string]any {
	t.Helper()
	p, down, _ := newRTVI(t, Params{Capabilities: &Capabilities{AudioIn: boolPtr(true), Metrics: boolPtr(true)}})
	client(t, p, "client-ready", "r1", map[string]any{"version": ProtocolVersion, "about": map[string]any{"library": "test"}})
	client(t, p, "nope", "u1", nil)
	p.SendServerMessage(map[string]any{"any": "thing"})
	p.SendServerResponse(ClientMessage{MsgID: "c1", Type: "ask", Data: 1}, map[string]any{"answer": 2})
	p.SendError("boom")

	params := DefaultObserverParams()
	params.BotLLMMarkerEnabled = true
	params.VADUserSpeakingEnabled = true
	params.STTRawTextEnabled = true
	params.LLMRawTextEnabled = true
	params.TTSRawTextEnabled = true
	params.UserAudioLevelEnabled = true
	params.BotAudioLevelEnabled = true
	params.AudioLevelPeriod = time.Nanosecond
	params.FunctionCallReportLevel = map[string]FunctionCallReportLevel{"*": FunctionCallReportFull}
	o := p.NewObserver(&params)

	interim := frames.NewInterimTranscriptionFrame("hel", "u1")
	interim.Speaker = &frames.TranscriptionSpeaker{Label: "A", Number: 1}
	value := 0.5
	interim.Perception = []frames.PerceptionSignal{{Name: "emotion", Labels: []frames.PerceptionLabel{{Label: "calm", Confidence: 0.9}}, Value: &value}}
	tts := frames.NewTTSTextFrame("Hello there.", frames.TextTypeSentence, "ctx")
	tts.WillBeSpoken = true
	progress := frames.NewAggregatedTextProgressFrame(7, "ctx", "Hello", frames.TextTypeSentence, "Hello", " there.")
	usage := llm.Usage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3, CacheReadTokens: 1, CacheCreationTokens: 1, ReasoningTokens: 1}
	base := frames.MetricsBase{Processor: "svc", Model: "m"}
	node := frames.NewFlowNodeEnteredFrame("verify.check")
	node.PreviousNode, node.Function, node.Parent = "greet", "begin", "verify"
	node.NodeMetadata, node.FunctionMetadata = map[string]any{"step": 2}, map[string]any{"exit": "ok"}

	pushAll(o, DefaultOutputSource,
		frames.NewUserStartedSpeakingFrame(),
		frames.NewVADUserStartedSpeakingFrame(0.2),
		frames.NewVADUserStoppedSpeakingFrame(0.8),
		frames.NewUserMuteStartedFrame(),
		frames.NewUserMuteStoppedFrame(),
		interim,
		frames.NewTranscriptionFrame("hello", true),
		frames.NewUserStoppedSpeakingFrame(),
		frames.NewLLMContextFrame(llm.NewContext(llm.User("hello"))),
		NewSendTextFrame("m1", "typed", "u1"),
		frames.NewLLMFullResponseStartFrame(),
		frames.NewLLMTextFrame("Hello there."),
		frames.NewLLMMarkerResponseFrame("~ok", "~", "silent", []string{"~"}),
		frames.NewTTSStartedFrame(),
		frames.NewBotStartedSpeakingFrame(),
		tts,
		progress,
		frames.NewTTSStoppedFrame(),
		frames.NewLLMFullResponseEndFrame(),
		frames.NewBotStoppedSpeakingFrame(),
		frames.NewInterruptionFrame(),
		frames.NewAudioFrame(make([]byte, 320), 16000, 1),
		frames.NewTTSAudioFrame(make([]byte, 320), 16000, 1),
		frames.NewMetricsFrame(
			frames.TTFBMetricsData{MetricsBase: base, Value: time.Second},
			frames.TTFAMetricsData{MetricsBase: base, TTFA: time.Second, TTFB: time.Second, LeadingSilence: time.Second},
			frames.TTFATMetricsData{MetricsBase: base, TTFAT: time.Second, TTFB: time.Second, ThinkingTime: time.Second},
			frames.ProcessingMetricsData{MetricsBase: base, Value: time.Second},
			frames.LLMUsageMetricsData{MetricsBase: base, Value: usage},
			frames.STTUsageMetricsData{MetricsBase: base, Value: frames.STTUsage{AudioSeconds: 1}},
			frames.TTSUsageMetricsData{MetricsBase: base, Value: 12},
		),
		frames.NewFunctionCallsStartedFrame([]frames.FunctionCallInfo{{ToolCallID: "c1", FunctionName: "weather"}}),
		frames.NewFunctionCallInProgressFrame("c1", "weather", map[string]any{"city": "Lisbon"}, false),
		frames.NewFunctionCallResultFrame("c1", "weather", map[string]any{"sky": "clear"}, nil),
		frames.NewFunctionCallCancelFrame("c2", "weather"),
		node,
	)

	var out []map[string]any
	for _, f := range down.frames() {
		u, ok := f.(*frames.OutputTransportMessageUrgentFrame)
		if !ok {
			continue
		}
		raw, err := json.Marshal(u.Message)
		if err != nil {
			t.Fatal(err)
		}
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		out = append(out, m)
	}
	return out
}

func TestServerMessagesMatchSpec(t *testing.T) {
	spec, server := loadSpec(t)
	if spec.Info.Version != ProtocolVersion {
		t.Fatalf("spec version %s, ProtocolVersion %s", spec.Info.Version, ProtocolVersion)
	}
	emitted := map[string]bool{}
	var problems []string
	for _, m := range everyServerMessage(t) {
		typ, _ := m["type"].(string)
		emitted[typ] = true
		payload, ok := server[typ]
		if !ok {
			problems = append(problems, fmt.Sprintf("%s: not a server message in the spec", typ))
			continue
		}
		problems = append(problems, spec.check(typ, m, payload)...)
	}
	for _, typ := range []string{
		TypeBotReady, TypeError, TypeErrorResponse, TypeServerMessage, TypeServerResponse,
		TypeBotStartedSpeaking, TypeBotStoppedSpeaking, TypeBotInterrupted, TypeUserStartedSpeaking,
		TypeUserStoppedSpeaking, TypeVADUserStartedSpeaking, TypeVADUserStoppedSpeaking, TypeUserMuteStarted,
		TypeUserMuteStopped, TypeUserTranscription, TypeUserInput, TypeUserLLMText, TypeBotLLMStarted,
		TypeBotLLMStopped, TypeBotLLMText, TypeBotLLMMarker, TypeBotTranscription, TypeBotTTSStarted,
		TypeBotTTSStopped, TypeBotTTSText, TypeBotOutput, TypeSTTRawText, TypeLLMRawText, TypeTTSRawText,
		TypeMetrics, TypeLLMFunctionCallStarted, TypeLLMFunctionCallInProgress, TypeLLMFunctionCallStopped,
		TypeUserAudioLevel, TypeBotAudioLevel, TypeFlowNodeEntered,
	} {
		if !emitted[typ] {
			problems = append(problems, fmt.Sprintf("%s: not emitted by the test, so not checked", typ))
		}
	}
	if len(problems) > 0 {
		t.Fatal(errors.New(strings.Join(problems, "\n")))
	}
}
