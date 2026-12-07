package deepgram

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/square-key-labs/strawgo-ai/src/services/tts"
)

func TestFluxHTTPTTSRequest(t *testing.T) {
	var query url.Values
	var auth, text string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		query, auth = r.URL.Query(), r.Header.Get("Authorization")
		var body struct {
			Text string `json:"text"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		text = body.Text
		if r.URL.Path != "/v2/speak" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		_, _ = w.Write(make([]byte, 640))
	}))
	t.Cleanup(srv.Close)
	expressivity, normalize, optOut := 1, true, false
	s := NewFluxHTTPTTSService(FluxHTTPTTSConfig{
		APIKey: "key", URL: srv.URL + "/v2/speak", Speed: 1.05, Expressivity: &expressivity,
		NormalizeVolume: &normalize, MIPOptOut: &optOut, Tags: []string{"a", "b"},
	})
	if st := s.Settings(); st.Voice != DefaultFluxTTSVoice || st.Model != DefaultFluxTTSVoice {
		t.Fatalf("settings = %+v", st)
	}
	body, err := s.Synthesize(context.Background(), tts.Request{Text: "Hello.", Settings: s.Settings(), SampleRate: 16000})
	if err != nil {
		t.Fatal(err)
	}
	audio, _ := io.ReadAll(body)
	body.Close()
	if len(audio) != 640 || auth != "Token key" || text != "Hello." {
		t.Fatalf("audio=%d auth=%q text=%q", len(audio), auth, text)
	}
	want := "container=none&encoding=linear16&expressivity=1&mip_opt_out=false&model=flux-heather-en&normalize_volume=true&sample_rate=16000&speed=1.05&tag=a&tag=b"
	if got := query.Encode(); got != want {
		t.Fatalf("query\n got %s\nwant %s", got, want)
	}
}

func TestFluxHTTPTTSErrorStatus(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte("bad voice"))
	}))
	t.Cleanup(srv.Close)
	s := NewFluxHTTPTTSService(FluxHTTPTTSConfig{APIKey: "k", URL: srv.URL})
	if _, err := s.Synthesize(context.Background(), tts.Request{Text: "Hi.", Settings: s.Settings(), SampleRate: 24000}); err == nil || !strings.Contains(err.Error(), "400: bad voice") {
		t.Fatalf("err = %v", err)
	}
}
