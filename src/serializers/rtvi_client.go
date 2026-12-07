package serializers

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/square-key-labs/strawgo-ai/src/frames"
)

type RTVIClientSerializer struct {
	nextID uint64
}

func NewRTVIClientSerializer() *RTVIClientSerializer {
	return &RTVIClientSerializer{}
}

func (s *RTVIClientSerializer) SerializeAudio(dst []Message, pcm []byte, sampleRate int) ([]Message, error) {
	s.nextID++
	buf := make([]byte, 0, 128+base64.StdEncoding.EncodedLen(len(pcm)))
	buf = append(buf, `{"label":"rtvi-ai","type":"raw-audio","id":"`...)
	buf = strconv.AppendUint(buf, s.nextID, 10)
	buf = append(buf, `","data":{"base64Audio":"`...)
	buf = base64.StdEncoding.AppendEncode(buf, pcm)
	buf = append(buf, `","sampleRate":`...)
	buf = strconv.AppendInt(buf, int64(sampleRate), 10)
	buf = append(buf, `,"numChannels":1}}`...)
	return append(dst, Message{Type: TextMessage, Data: buf}), nil
}

func (s *RTVIClientSerializer) Serialize(dst []Message, frame frames.Frame) ([]Message, error) {
	var msg any
	switch f := frame.(type) {
	case *frames.OutputTransportMessageFrame:
		msg = f.Message
	case *frames.OutputTransportMessageUrgentFrame:
		msg = f.Message
	default:
		if out, ok, err := serializeAudioFrame(s, nil, dst, frame, 0); ok {
			return out, err
		}
		return dst, nil
	}
	if !isRTVIMessage(msg) {
		return dst, nil
	}
	out, _, err := transportMessage(dst, frame, false)
	return out, err
}

func (s *RTVIClientSerializer) Deserialize(msg Message) (frames.Frame, error) {
	var m map[string]any
	if err := json.Unmarshal(msg.Data, &m); err != nil {
		return nil, fmt.Errorf("rtvi client: %w", err)
	}
	if m["label"] != rtviMessageLabel {
		return nil, nil
	}
	return frames.NewInputTransportMessageFrame(m), nil
}
