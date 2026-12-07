package main

import (
	"context"
	"log"
	"os"
	"os/signal"
	"strconv"
	"syscall"

	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/llm"
	"github.com/square-key-labs/strawgo-ai/src/logger"
	"github.com/square-key-labs/strawgo-ai/src/pipeline"
	"github.com/square-key-labs/strawgo-ai/src/processors"
	"github.com/square-key-labs/strawgo-ai/src/processors/aggregators"
	"github.com/square-key-labs/strawgo-ai/src/services/cartesia"
	"github.com/square-key-labs/strawgo-ai/src/services/deepgram"
	"github.com/square-key-labs/strawgo-ai/src/services/openai"
	"github.com/square-key-labs/strawgo-ai/src/transports/sip"
)

func main() {
	logger.Init()
	cfg := sip.Config{
		Transport:    envOr("SIP_TRANSPORT", "udp"),
		Host:         os.Getenv("SIP_HOST"),
		Port:         envInt("SIP_PORT", 5060),
		ExternalHost: os.Getenv("SIP_EXTERNAL_HOST"),
		TLS:          sip.TLSConfig{CAFile: os.Getenv("SIP_TLS_CA_FILE")},
		Handler:      runCall,
		Params:       sip.Params{AudioInSampleRate: 16000},
	}
	if os.Getenv("SIP_SRTP") == "required" {
		cfg.MediaEncryption = sip.MediaEncryptionSRTP
	}
	if registrar := os.Getenv("SIP_REGISTRAR"); registrar != "" {
		cfg.Registration = &sip.Registration{
			Registrar: registrar,
			Domain:    os.Getenv("SIP_DOMAIN"),
			Username:  os.Getenv("SIP_USERNAME"),
			Password:  os.Getenv("SIP_PASSWORD"),
		}
	}
	ep, err := sip.NewEndpoint(cfg)
	if err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := ep.Start(ctx); err != nil {
		log.Fatal(err)
	}
	defer ep.Close()
	log.Printf("listening on %s", ep.Addr())
	if target := os.Getenv("DIAL"); target != "" {
		call, err := ep.Dial(ctx, target, sip.DialOptions{})
		if err != nil {
			log.Fatal(err)
		}
		go func() {
			if err := runCall(ctx, call); err != nil {
				log.Print(err)
			}
		}()
	}
	<-ctx.Done()
}

func runCall(ctx context.Context, call *sip.Call) error {
	log.Printf("call %s from %s (SRTP %v)", call.CallID(), call.From(), call.MediaEncrypted())
	stt := deepgram.NewSTTService(deepgram.STTConfig{APIKey: os.Getenv("DEEPGRAM_API_KEY"), Model: "nova-3", Language: "en"})
	llmSvc := openai.NewLLMService(openai.LLMConfig{APIKey: os.Getenv("OPENAI_API_KEY"), Model: "gpt-4.1-mini", SystemPrompt: "You are a friendly phone assistant. Answer in one short sentence."})
	tts := cartesia.NewTTSService(cartesia.TTSConfig{APIKey: os.Getenv("CARTESIA_API_KEY"), VoiceID: os.Getenv("CARTESIA_VOICE_ID"), Model: "sonic-2", Language: "en"})

	pair := aggregators.NewContextAggregatorPair(llm.NewContext(), aggregators.ContextAggregatorPairParams{})
	task := pipeline.NewPipelineTask(pipeline.NewPipeline([]processors.FrameProcessor{
		call.Input(), stt, pair.User(), llmSvc, tts, call.Output(), pair.Assistant(),
	}))
	if err := task.QueueFrame(frames.NewTTSSpeakFrame("Hi there! How can I help you today?")); err != nil {
		return err
	}
	return task.Run(ctx)
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func envInt(key string, fallback int) int {
	if n, err := strconv.Atoi(os.Getenv(key)); err == nil {
		return n
	}
	return fallback
}
