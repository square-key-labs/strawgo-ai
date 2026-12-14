package user_stop_test

import (
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/square-key-labs/strawgo-ai/src/audio/turn"
	"github.com/square-key-labs/strawgo-ai/src/frames"
	"github.com/square-key-labs/strawgo-ai/src/turns/user_stop"
)

type mockTurnAnalyzer struct {
	mu          sync.Mutex
	state       turn.EndOfTurnState
	err         error
	clearCalled int
	analyzeCall int
	metrics     *turn.TurnMetrics
}

func (m *mockTurnAnalyzer) AppendAudio(_ []byte, _ bool) turn.EndOfTurnState {
	return turn.TurnIncomplete
}

func (m *mockTurnAnalyzer) AnalyzeEndOfTurn() (turn.EndOfTurnState, *turn.TurnMetrics, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.analyzeCall++
	return m.state, m.metrics, m.err
}

func (m *mockTurnAnalyzer) SpeechTriggered() bool { return false }

func (m *mockTurnAnalyzer) SetSampleRate(_ int) {}

func (m *mockTurnAnalyzer) Clear() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.clearCalled++
}

func TestTurnAnalyzerStopStrategy(t *testing.T) {
	mock := &mockTurnAnalyzer{state: turn.TurnComplete}
	strategy := user_stop.NewTurnAnalyzerUserTurnStopStrategy(mock)

	if !strategy.ShouldStop(frames.NewTranscriptionFrame("hello", true)) {
		t.Fatalf("expected turn complete from analyzer to stop")
	}

	if strategy.ShouldStop(frames.NewTextFrame("ignore")) {
		t.Fatalf("expected non-transcription frame to not trigger analyzer")
	}
}

func TestTurnAnalyzerStopStrategyHandlesErrorAndReset(t *testing.T) {
	mock := &mockTurnAnalyzer{state: turn.TurnComplete, err: errors.New("boom")}
	strategy := user_stop.NewTurnAnalyzerUserTurnStopStrategy(mock)

	if strategy.ShouldStop(frames.NewTranscriptionFrame("hello", true)) {
		t.Fatalf("expected analyzer error to not stop")
	}

	strategy.Reset()

	mock.mu.Lock()
	clearCount := mock.clearCalled
	analyzeCount := mock.analyzeCall
	mock.mu.Unlock()

	if clearCount != 1 {
		t.Fatalf("expected reset to call clear once, got %d", clearCount)
	}

	if analyzeCount != 1 {
		t.Fatalf("expected one analyze call, got %d", analyzeCount)
	}
}

func TestTurnAnalyzerStopStrategyReportsMetricsOnce(t *testing.T) {
	mock := &mockTurnAnalyzer{
		state:   turn.TurnIncomplete,
		metrics: &turn.TurnMetrics{IsComplete: false, Probability: 0.25, TotalTimeMs: 12},
	}
	strategy := user_stop.NewTurnAnalyzerUserTurnStopStrategy(mock)
	var reporter user_stop.TurnMetricsReporter = strategy

	if _, ok := reporter.TakeTurnMetrics(); ok {
		t.Fatal("metrics reported before any analysis")
	}
	if strategy.ShouldStop(frames.NewTranscriptionFrame("hello", true)) {
		t.Fatal("incomplete turn must not stop")
	}
	got, ok := reporter.TakeTurnMetrics()
	if !ok || got != *mock.metrics {
		t.Fatalf("metrics = %+v, %v", got, ok)
	}
	if _, ok := reporter.TakeTurnMetrics(); ok {
		t.Fatal("metrics reported twice")
	}
}

func TestTurnAnalyzerStopStrategyAnalyzesOnTranscriptionFinalized(t *testing.T) {
	mock := &mockTurnAnalyzer{state: turn.TurnComplete}
	strategy := user_stop.NewTurnAnalyzerUserTurnStopStrategy(mock)
	if !strategy.ShouldStop(frames.NewTranscriptionFinalizedFrame()) {
		t.Fatalf("expected a confirmed finalization to be analyzed like a final transcript")
	}
}

func TestTurnAnalyzerStopStrategyWaitsForTheFinalizedSpeakerRun(t *testing.T) {
	mock := &mockTurnAnalyzer{state: turn.TurnComplete}
	strategy := user_stop.NewTurnAnalyzerUserTurnStopStrategy(mock)
	if strategy.ShouldStop(speakerRun("hi there", "0", false)) {
		t.Fatalf("expected the first speaker run to leave the turn open")
	}
	if !strategy.ShouldStop(speakerRun("hello", "1", true)) {
		t.Fatalf("expected the finalized speaker run to end the turn")
	}
}

func TestTurnAnalyzerStopStrategyAnalyzesUnfinalizedFinalsAfterAFinalizedTurn(t *testing.T) {
	mock := &mockTurnAnalyzer{state: turn.TurnComplete}
	strategy := user_stop.NewTurnAnalyzerUserTurnStopStrategy(mock)
	if !strategy.ShouldStop(finalizedTranscript("turn one")) {
		t.Fatalf("expected the finalized transcript to end the first turn")
	}
	strategy.Reset()
	if !strategy.ShouldStop(frames.NewTranscriptionFrame("yes", true)) {
		t.Fatalf("expected an unfinalized final transcript to be analyzed")
	}
}

type orderedAnalyzer struct {
	mockTurnAnalyzer
	entered chan struct{}
	release chan struct{}
	events  []string
}

func (a *orderedAnalyzer) AnalyzeEndOfTurn() (turn.EndOfTurnState, *turn.TurnMetrics, error) {
	close(a.entered)
	<-a.release
	a.events = append(a.events, "analyzed")
	return turn.TurnComplete, nil, nil
}

func (a *orderedAnalyzer) Clear() { a.events = append(a.events, "cleared") }

func TestTurnAnalyzerStopStrategyResetWaitsForTheRunningAnalysis(t *testing.T) {
	a := &orderedAnalyzer{entered: make(chan struct{}), release: make(chan struct{})}
	strategy := user_stop.NewTurnAnalyzerUserTurnStopStrategy(a)
	strategy.SetWake(func() {})
	strategy.ShouldStop(frames.NewTranscriptionFrame("hello", true))
	<-a.entered
	reset := make(chan struct{})
	go func() {
		strategy.Reset()
		close(reset)
	}()
	time.Sleep(20 * time.Millisecond)
	close(a.release)
	<-reset
	if want := []string{"analyzed", "cleared"}; len(a.events) != 2 || a.events[0] != want[0] || a.events[1] != want[1] {
		t.Fatalf("events = %q, want %q", a.events, want)
	}
}
