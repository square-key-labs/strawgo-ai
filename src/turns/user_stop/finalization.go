package user_stop

import "github.com/square-key-labs/strawgo-ai/src/turns/internal/frameinfo"

func moreRunsFollow(frame any) bool {
	return frameinfo.HasSpeaker(frame) && !frameinfo.IsFinalized(frame)
}
