package zoom

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"unicode"

	"github.com/google/uuid"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/httpclient"
	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

const (
	DefaultTTSURL    = "https://api.zoom.us/v2/aiservices/tts/synthesize"
	DefaultTTSVoice  = "jenna"
	NativeSampleRate = 44100
	maxInputChars    = 4000
)

type TTSConfig struct {
	APIKey     string
	URL        string
	Voice      string
	Speed      float64
	Volume     float64
	SampleRate int
	HTTPClient *http.Client
}

type HTTPTTSService struct {
	*tts.Base
	apiKey string
	url    string
	volume float64
	client *http.Client
}

func NewHTTPTTSService(config TTSConfig) *HTTPTTSService {
	settings := frames.TTSSettings{Voice: config.Voice}
	if settings.Voice == "" {
		settings.Voice = DefaultTTSVoice
	}
	if config.Speed > 0 {
		speed := config.Speed
		settings.Speed = &speed
	}
	u := config.URL
	if u == "" {
		u = DefaultTTSURL
	}
	client := config.HTTPClient
	if client == nil {
		client = httpclient.Default()
	}
	s := &HTTPTTSService{apiKey: config.APIKey, url: u, volume: config.Volume, client: client}
	s.Base = tts.NewHTTP("ZoomHTTPTTS", s, tts.Options{Settings: settings, SampleRate: config.SampleRate})
	return s
}

func splitText(text string) []string {
	var pieces []string
	runes := []rune(text)
	for len(runes) > maxInputChars {
		cut := -1
		for i := maxInputChars; i > 0; i-- {
			if runes[i] == ' ' {
				cut = i
				break
			}
		}
		if cut <= 0 {
			cut = maxInputChars
		}
		pieces = append(pieces, string(runes[:cut]))
		runes = []rune(strings.TrimLeftFunc(string(runes[cut:]), unicode.IsSpace))
	}
	if len(runes) > 0 {
		pieces = append(pieces, string(runes))
	}
	return pieces
}

type statusError struct {
	status int
	msg    string
}

func (e *statusError) Error() string       { return e.msg }
func (e *statusError) HTTPStatusCode() int { return e.status }

func describe(status int, body []byte) string {
	parts := []string{fmt.Sprintf("HTTP %d", status)}
	var reason struct {
		Reason  any `json:"reason"`
		Message any `json:"message"`
	}
	if err := json.Unmarshal(body, &reason); err == nil {
		for _, p := range []any{reason.Reason, reason.Message} {
			if p != nil && p != "" {
				parts = append(parts, fmt.Sprint(p))
			}
		}
	} else if text := strings.TrimSpace(string(body)); text != "" {
		parts = append(parts, text)
	}
	return strings.Join(parts, " ")
}

func (s *HTTPTTSService) payload(text string, settings frames.TTSSettings) ([]byte, error) {
	body := map[string]any{"input": text, "response_format": "pcm_44100"}
	if settings.Voice != "" {
		body["voice"] = settings.Voice
	}
	if settings.Speed != nil && *settings.Speed > 0 {
		body["speed"] = *settings.Speed
	}
	if s.volume > 0 {
		body["volume"] = s.volume
	}
	return json.Marshal(body)
}

func (s *HTTPTTSService) Synthesize(ctx context.Context, req tts.Request) (io.ReadCloser, error) {
	pieces := splitText(req.Text)
	if len(pieces) == 0 {
		return io.NopCloser(bytes.NewReader(nil)), nil
	}
	if len(pieces) == 1 {
		body, err := s.request(ctx, pieces[0], req.Settings)
		if err != nil {
			return nil, err
		}
		return tts.NewReadCloser(tts.ResampleReader(body, NativeSampleRate, req.SampleRate), body), nil
	}
	ctx, cancel := context.WithCancel(ctx)
	first, err := s.request(ctx, pieces[0], req.Settings)
	if err != nil {
		cancel()
		return nil, err
	}
	pr, pw := io.Pipe()
	go func() {
		defer cancel()
		body := first
		for i := 0; ; i++ {
			_, err := io.Copy(pw, body)
			body.Close()
			if err != nil || i+1 == len(pieces) {
				pw.CloseWithError(err)
				return
			}
			if body, err = s.request(ctx, pieces[i+1], req.Settings); err != nil {
				pw.CloseWithError(err)
				return
			}
		}
	}()
	return tts.NewReadCloser(tts.ResampleReader(pr, NativeSampleRate, req.SampleRate), cancelCloser{pr, cancel}), nil
}

type cancelCloser struct {
	io.Closer
	cancel context.CancelFunc
}

func (c cancelCloser) Close() error {
	c.cancel()
	return c.Closer.Close()
}

func (s *HTTPTTSService) request(ctx context.Context, text string, settings frames.TTSSettings) (io.ReadCloser, error) {
	payload, err := s.payload(text, settings)
	if err != nil {
		return nil, err
	}
	trackingID := "zoom_ai_community_strawgo_" + uuid.NewString()
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, s.url, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+s.apiKey)
	httpReq.Header.Set("User-Agent", "strawgo")
	httpReq.Header.Set("x-zm-trackingid", trackingID)
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := s.client.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("zoom TTS request failed (x-zm-trackingid %s): %w", trackingID, err)
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		return nil, &statusError{status: resp.StatusCode, msg: fmt.Sprintf("zoom TTS error: %s (x-zm-trackingid %s)", describe(resp.StatusCode, body), trackingID)}
	}
	return resp.Body, nil
}
