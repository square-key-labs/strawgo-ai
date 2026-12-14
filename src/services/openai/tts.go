package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/httpclient"
	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

const (
	DefaultTTSModel      = "gpt-4o-mini-tts"
	DefaultTTSVoice      = "alloy"
	TTSNativeSampleRate  = 24000
	ttsInstructionsField = "instructions"
)

var ValidTTSVoices = map[string]bool{
	"alloy": true, "ash": true, "ballad": true, "cedar": true, "coral": true, "echo": true, "fable": true,
	"marin": true, "nova": true, "onyx": true, "sage": true, "shimmer": true, "verse": true,
}

type TTSConfig struct {
	APIKey       string
	BaseURL      string
	Model        string
	Voice        string
	Instructions string
	Speed        float64
	SampleRate   int
	HTTPClient   *http.Client
}

type TTSService struct {
	*tts.Base
	apiKey  string
	baseURL string
	client  *http.Client
}

func NewTTSService(config TTSConfig) *TTSService {
	settings := frames.TTSSettings{Model: config.Model, Voice: config.Voice}
	if settings.Model == "" {
		settings.Model = DefaultTTSModel
	}
	if settings.Voice == "" {
		settings.Voice = DefaultTTSVoice
	}
	if config.Speed > 0 {
		speed := config.Speed
		settings.Speed = &speed
	}
	if config.Instructions != "" {
		settings.Extra = map[string]any{ttsInstructionsField: config.Instructions}
	}
	baseURL := strings.TrimRight(config.BaseURL, "/")
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	client := config.HTTPClient
	if client == nil {
		client = httpclient.Default()
	}
	s := &TTSService{apiKey: config.APIKey, baseURL: baseURL, client: client}
	s.Base = tts.NewHTTP("OpenAITTS", s, tts.Options{Settings: settings, SampleRate: config.SampleRate})
	return s
}

func (s *TTSService) Synthesize(ctx context.Context, req tts.Request) (io.ReadCloser, error) {
	if s.baseURL == DefaultBaseURL && !ValidTTSVoices[req.Settings.Voice] {
		return nil, fmt.Errorf("openai TTS voice %q is not supported", req.Settings.Voice)
	}
	body := map[string]any{
		"input":           req.Text,
		"model":           req.Settings.Model,
		"voice":           req.Settings.Voice,
		"response_format": "pcm",
	}
	if v, ok := req.Settings.Extra[ttsInstructionsField].(string); ok && v != "" {
		body[ttsInstructionsField] = v
	}
	if req.Settings.Speed != nil && *req.Settings.Speed > 0 {
		body["speed"] = *req.Settings.Speed
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, s.baseURL+"/audio/speech", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+s.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := s.client.Do(httpReq)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		return nil, fmt.Errorf("openai TTS HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	return tts.NewReadCloser(tts.ResampleReader(resp.Body, TTSNativeSampleRate, req.SampleRate), resp.Body), nil
}
