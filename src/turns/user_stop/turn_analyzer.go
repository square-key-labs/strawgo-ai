package user_stop

import (
	"sync"

	"github.com/square-key-labs/strawgo-ai/src/audio/turn"
	"github.com/square-key-labs/strawgo-ai/src/turns/internal/frameinfo"
)

type TurnAnalyzerUserTurnStopStrategy struct {
	analyzer   turn.TurnAnalyzer
	mu         sync.Mutex
	metrics    turn.TurnMetrics
	hasMetrics bool
	source     finalization
}

func NewTurnAnalyzerUserTurnStopStrategy(analyzer turn.TurnAnalyzer) *TurnAnalyzerUserTurnStopStrategy {
	return &TurnAnalyzerUserTurnStopStrategy{analyzer: analyzer}
}

func (s *TurnAnalyzerUserTurnStopStrategy) ShouldStop(frame any) bool {
	if s.analyzer == nil {
		return false
	}
	name := frameinfo.Name(frame)
	if name != "TranscriptionFinalizedFrame" && (name != "TranscriptionFrame" || !frameinfo.IsFinal(frame)) {
		return false
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if name == "TranscriptionFinalizedFrame" {
		s.source.confirmed()
	} else if !s.source.ends(frame) {
		return false
	}

	state, metrics, err := s.analyzer.AnalyzeEndOfTurn()
	if err != nil {
		return false
	}
	if metrics != nil {
		s.metrics, s.hasMetrics = *metrics, true
	}
	return state == turn.TurnComplete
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
	defer s.mu.Unlock()
	if s.analyzer != nil {
		s.analyzer.Clear()
	}
}
