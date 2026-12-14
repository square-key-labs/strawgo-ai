package user_stop

import (
	"context"
	"sync"

	"github.com/square-key-labs/strawgo-ai/src/audio/turn"
	"github.com/square-key-labs/strawgo-ai/src/turns/internal/frameinfo"
)

type TurnAnalyzerUserTurnStopStrategy struct {
	analyzer   turn.TurnAnalyzer
	mu         sync.Mutex
	run        sync.Mutex
	metrics    turn.TurnMetrics
	hasMetrics bool
	wake       func()
	gen        uint64
	cancel     context.CancelFunc
	complete   bool
}

func NewTurnAnalyzerUserTurnStopStrategy(analyzer turn.TurnAnalyzer) *TurnAnalyzerUserTurnStopStrategy {
	return &TurnAnalyzerUserTurnStopStrategy{analyzer: analyzer}
}

func (s *TurnAnalyzerUserTurnStopStrategy) SetWake(wake func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.wake = wake
}

func (s *TurnAnalyzerUserTurnStopStrategy) ShouldStop(frame any) bool {
	if s.analyzer == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	name := frameinfo.Name(frame)
	if frameinfo.IsUserStarted(name) {
		s.discardLocked()
		return false
	}
	if name != "TranscriptionFinalizedFrame" && (name != "TranscriptionFrame" || !frameinfo.IsFinal(frame)) {
		complete := s.complete
		s.complete = false
		return complete
	}
	if moreRunsFollow(frame) {
		return false
	}
	if s.wake == nil {
		return s.recordLocked(s.analyzer.AnalyzeEndOfTurn())
	}

	s.discardLocked()
	ctx, cancel := context.WithCancel(context.Background())
	s.cancel = cancel
	go s.analyze(ctx, s.gen, s.wake)
	return false
}

func (s *TurnAnalyzerUserTurnStopStrategy) analyze(ctx context.Context, gen uint64, wake func()) {
	s.run.Lock()
	state, metrics, err := turn.AnalyzeEndOfTurn(ctx, s.analyzer)
	s.run.Unlock()

	s.mu.Lock()
	current := gen == s.gen
	if current {
		s.complete = s.recordLocked(state, metrics, err)
		s.cancel()
		s.cancel = nil
	}
	s.mu.Unlock()
	if current {
		wake()
	}
}

func (s *TurnAnalyzerUserTurnStopStrategy) recordLocked(state turn.EndOfTurnState, metrics *turn.TurnMetrics, err error) bool {
	if err != nil {
		return false
	}
	if metrics != nil {
		s.metrics, s.hasMetrics = *metrics, true
	}
	return state == turn.TurnComplete
}

func (s *TurnAnalyzerUserTurnStopStrategy) discardLocked() {
	s.gen++
	s.complete = false
	if s.cancel != nil {
		s.cancel()
		s.cancel = nil
	}
}

func (s *TurnAnalyzerUserTurnStopStrategy) TakeTurnMetrics() (turn.TurnMetrics, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	metrics, ok := s.metrics, s.hasMetrics
	s.metrics, s.hasMetrics = turn.TurnMetrics{}, false
	return metrics, ok
}

func (s *TurnAnalyzerUserTurnStopStrategy) Reset() {
	s.mu.Lock()
	s.discardLocked()
	s.mu.Unlock()
	if s.analyzer != nil {
		s.run.Lock()
		s.analyzer.Clear()
		s.run.Unlock()
	}
}
