package frames

import "time"

type BackgroundWorkStartedFrame struct {
	*SystemFrame
	WorkID string
}

func NewBackgroundWorkStartedFrame(workID string) *BackgroundWorkStartedFrame {
	return &BackgroundWorkStartedFrame{
		SystemFrame: newSystemFrame("BackgroundWorkStartedFrame"),
		WorkID:      workID,
	}
}

type BackgroundWorkFinishedFrame struct {
	*SystemFrame
	WorkID string
}

func NewBackgroundWorkFinishedFrame(workID string) *BackgroundWorkFinishedFrame {
	return &BackgroundWorkFinishedFrame{
		SystemFrame: newSystemFrame("BackgroundWorkFinishedFrame"),
		WorkID:      workID,
	}
}

type UserWaitingFrame struct {
	*SystemFrame
	QuietFor time.Duration
}

func NewUserWaitingFrame(quietFor time.Duration) *UserWaitingFrame {
	return &UserWaitingFrame{
		SystemFrame: newSystemFrame("UserWaitingFrame"),
		QuietFor:    quietFor,
	}
}

type UserWaitingTimeoutUpdateFrame struct {
	*SystemFrame
	Timeout time.Duration
}

func NewUserWaitingTimeoutUpdateFrame(timeout time.Duration) *UserWaitingTimeoutUpdateFrame {
	return &UserWaitingTimeoutUpdateFrame{
		SystemFrame: newSystemFrame("UserWaitingTimeoutUpdateFrame"),
		Timeout:     timeout,
	}
}

type TranscriptionFinalizedFrame struct {
	*DataFrame
	UserID    string
	Timestamp time.Time
}

func NewTranscriptionFinalizedFrame() *TranscriptionFinalizedFrame {
	return &TranscriptionFinalizedFrame{
		DataFrame: newUninterruptibleDataFrame("TranscriptionFinalizedFrame"),
		Timestamp: time.Now(),
	}
}
