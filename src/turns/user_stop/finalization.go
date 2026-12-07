package user_stop

import "github.com/square-key-labs/strawgo-ai/src/turns/internal/frameinfo"

type finalization struct {
	reported bool
}

func (f *finalization) confirmed() {
	f.reported = true
}

func (f *finalization) ends(frame any) bool {
	finalized := frameinfo.IsFinalized(frame)
	if finalized || frameinfo.HasSpeaker(frame) {
		f.reported = true
	}
	return finalized || !f.reported
}
