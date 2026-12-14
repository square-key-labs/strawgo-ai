package deepgram

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/httpclient"
	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

const (
	DeepgramFluxHTTPTTSURL = "https://api.deepgram.com/v2/speak"
	DefaultFluxTTSVoice    = "flux-heather-en"
)

type FluxHTTPTTSConfig struct {
	APIKey          string
	Voice           string
	SampleRate      int
	Speed           float64
	Expressivity    *int
	NormalizeVolume *bool
	MIPOptOut       *bool
	Tags            []string
	URL             string
	HTTPClient      *http.Client
}

type FluxHTTPTTSService struct {
	*tts.Base
	apiKey          string
	expressivity    *int
	normalizeVolume *bool
	mipOptOut       *bool
	tags            []string
	url             string
	client          *http.Client
}

func NewFluxHTTPTTSService(config FluxHTTPTTSConfig) *FluxHTTPTTSService {
	voice := config.Voice
	if voice == "" {
		voice = DefaultFluxTTSVoice
	}
	u := config.URL
	if u == "" {
		u = DeepgramFluxHTTPTTSURL
	}
	client := config.HTTPClient
	if client == nil {
		client = httpclient.Default()
	}
	settings := frames.TTSSettings{Model: voice, Voice: voice}
	if config.Speed > 0 {
		speed := config.Speed
		settings.Speed = &speed
	}
	s := &FluxHTTPTTSService{
		apiKey:          config.APIKey,
		expressivity:    config.Expressivity,
		normalizeVolume: config.NormalizeVolume,
		mipOptOut:       config.MIPOptOut,
		tags:            config.Tags,
		url:             u,
		client:          client,
	}
	s.Base = tts.NewHTTP("DeepgramFluxHTTPTTS", s, tts.Options{Settings: settings, SampleRate: config.SampleRate})
	return s
}

func (s *FluxHTTPTTSService) Synthesize(ctx context.Context, req tts.Request) (io.ReadCloser, error) {
	q := url.Values{}
	q.Set("model", req.Settings.Voice)
	q.Set("encoding", "linear16")
	q.Set("sample_rate", strconv.Itoa(req.SampleRate))
	q.Set("container", "none")
	if req.Settings.Speed != nil && *req.Settings.Speed > 0 {
		q.Set("speed", strconv.FormatFloat(*req.Settings.Speed, 'f', -1, 64))
	}
	if s.expressivity != nil {
		q.Set("expressivity", strconv.Itoa(*s.expressivity))
	}
	if s.normalizeVolume != nil {
		q.Set("normalize_volume", strconv.FormatBool(*s.normalizeVolume))
	}
	if s.mipOptOut != nil {
		q.Set("mip_opt_out", strconv.FormatBool(*s.mipOptOut))
	}
	for _, tag := range s.tags {
		q.Add("tag", tag)
	}
	payload, err := json.Marshal(struct {
		Text string `json:"text"`
	}{Text: req.Text})
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, s.url+"?"+q.Encode(), bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Authorization", "Token "+s.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := s.client.Do(httpReq)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		return nil, fmt.Errorf("deepgram flux TTS HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	return resp.Body, nil
}
