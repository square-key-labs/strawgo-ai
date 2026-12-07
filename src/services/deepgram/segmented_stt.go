package deepgram

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/services/stt"
)

const (
	DeepgramPrerecordedBaseURL = "https://api.deepgram.com"
	DefaultSegmentedModel      = "nova-3-general"
	DefaultSegmentedLanguage   = "en"
)

type SegmentedSTTConfig struct {
	APIKey         string
	BaseURL        string
	HTTPClient     *http.Client
	SampleRate     int
	Model          string
	Language       string
	DetectLanguage bool
	SmartFormat    bool
	FillerWords    bool
	Diarize        bool
	DiarizeModel   string
	Keyterms       []string
	RedactUsage    *bool
	MIPOptOut      *bool
	Tags           []string
	Extra          map[string]any
}

type SegmentedSTTService struct {
	*stt.Base
	apiKey  string
	baseURL string
	client  *http.Client
	cfg     SegmentedSTTConfig
}

type APIError struct {
	Status  int
	Message string
}

func (e *APIError) Error() string {
	return fmt.Sprintf("deepgram HTTP %d: %s", e.Status, e.Message)
}

func (e *APIError) HTTPStatusCode() int { return e.Status }

func NewSegmentedSTTService(config SegmentedSTTConfig) *SegmentedSTTService {
	if config.Model == "" {
		config.Model = DefaultSegmentedModel
	}
	if config.Language == "" {
		config.Language = DefaultSegmentedLanguage
	}
	if config.DiarizeModel == "" {
		config.DiarizeModel = "latest"
	}
	baseURL := config.BaseURL
	if baseURL == "" {
		baseURL = DeepgramPrerecordedBaseURL
	}
	client := config.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	s := &SegmentedSTTService{
		apiKey:  config.APIKey,
		baseURL: strings.TrimRight(baseURL, "/"),
		client:  client,
		cfg:     config,
	}
	s.Base = stt.NewSegmented("DeepgramSegmentedSTT", s, stt.Options{
		Provider:   "deepgram",
		Settings:   frames.STTSettings{Model: config.Model, Language: config.Language, Extra: config.Extra},
		SampleRate: config.SampleRate,
	})
	return s
}

func (s *SegmentedSTTService) query() url.Values {
	settings := s.Settings()
	q := url.Values{}
	q.Set("model", settings.Model)
	if settings.Language != "" {
		q.Set("language", settings.Language)
	}
	q.Set("detect_language", strconv.FormatBool(s.cfg.DetectLanguage))
	q.Set("punctuate", "true")
	q.Set("smart_format", strconv.FormatBool(s.cfg.SmartFormat))
	q.Set("filler_words", strconv.FormatBool(s.cfg.FillerWords))
	if s.cfg.Diarize {
		q.Set("diarize_model", s.cfg.DiarizeModel)
	}
	for _, k := range s.cfg.Keyterms {
		q.Add("keyterm", k)
	}
	if s.cfg.RedactUsage != nil {
		q.Set("redact_usage", strconv.FormatBool(*s.cfg.RedactUsage))
	}
	for _, t := range s.cfg.Tags {
		q.Add("tag", t)
	}
	if s.cfg.MIPOptOut != nil {
		q.Set("mip_opt_out", strconv.FormatBool(*s.cfg.MIPOptOut))
	}
	keys := make([]string, 0, len(settings.Extra))
	for k := range settings.Extra {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		q.Del(k)
		for _, v := range queryValues(settings.Extra[k]) {
			q.Add(k, v)
		}
	}
	return q
}

func queryValues(v any) []string {
	switch x := v.(type) {
	case nil:
		return nil
	case []string:
		return x
	case []any:
		var out []string
		for _, item := range x {
			out = append(out, queryValues(item)...)
		}
		return out
	case bool:
		return []string{strconv.FormatBool(x)}
	default:
		return []string{fmt.Sprint(x)}
	}
}

type prerecordedResponse struct {
	Results struct {
		Channels []struct {
			DetectedLanguage string `json:"detected_language"`
			Alternatives     []struct {
				Transcript string   `json:"transcript"`
				Languages  []string `json:"languages"`
				Words      []struct {
					Word           string `json:"word"`
					PunctuatedWord string `json:"punctuated_word"`
					Speaker        *int   `json:"speaker"`
				} `json:"words"`
			} `json:"alternatives"`
		} `json:"channels"`
	} `json:"results"`
}

func (s *SegmentedSTTService) Transcribe(ctx context.Context, wav []byte) (stt.Transcript, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.baseURL+"/v1/listen?"+s.query().Encode(), bytes.NewReader(wav))
	if err != nil {
		return stt.Transcript{}, err
	}
	req.Header.Set("Authorization", "Token "+s.apiKey)
	req.Header.Set("Content-Type", "audio/wav")
	resp, err := s.client.Do(req)
	if err != nil {
		return stt.Transcript{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return stt.Transcript{}, &APIError{Status: resp.StatusCode, Message: errorDetail(body)}
	}
	var result prerecordedResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return stt.Transcript{}, fmt.Errorf("decode deepgram response: %w", err)
	}
	if len(result.Results.Channels) == 0 || len(result.Results.Channels[0].Alternatives) == 0 {
		return stt.Transcript{}, nil
	}
	channel := result.Results.Channels[0]
	alt := channel.Alternatives[0]
	language := channel.DetectedLanguage
	if language == "" && len(alt.Languages) > 0 {
		language = alt.Languages[0]
	}
	if language == "" {
		language = s.Settings().Language
	}
	t := stt.Transcript{Text: strings.TrimSpace(alt.Transcript), Language: language}
	if s.cfg.Diarize {
		words := make([]stt.Word, len(alt.Words))
		for i, w := range alt.Words {
			words[i].Text = w.PunctuatedWord
			if words[i].Text == "" {
				words[i].Text = w.Word
			}
			if w.Speaker != nil {
				words[i].Speaker = strconv.Itoa(*w.Speaker)
			}
		}
		t.Runs = stt.SpeakerRuns(t.Text, words)
	}
	return t, nil
}

func errorDetail(body []byte) string {
	var e struct {
		ErrCode   string `json:"err_code"`
		ErrMsg    string `json:"err_msg"`
		RequestID string `json:"request_id"`
	}
	if json.Unmarshal(body, &e) != nil || (e.ErrCode == "" && e.ErrMsg == "") {
		return strings.TrimSpace(string(body))
	}
	parts := make([]string, 0, 2)
	for _, p := range []string{e.ErrCode, e.ErrMsg} {
		if p != "" {
			parts = append(parts, p)
		}
	}
	detail := strings.Join(parts, " - ")
	if e.RequestID != "" {
		detail += " (request_id: " + e.RequestID + ")"
	}
	return detail
}
