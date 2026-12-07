package tts

import (
	"bufio"
	"encoding/binary"
	"errors"
	"io"

	"github.com/square-key-labs/strawgo-ai/src/audio/resample"
)

type wavSkipper struct {
	r       *bufio.Reader
	skipped bool
}

func SkipWAVHeader(r io.Reader) io.Reader {
	return &wavSkipper{r: bufio.NewReaderSize(r, 4096)}
}

func (w *wavSkipper) Read(p []byte) (int, error) {
	if !w.skipped {
		w.skipped = true
		if err := w.skip(); err != nil {
			return 0, err
		}
	}
	return w.r.Read(p)
}

func (w *wavSkipper) skip() error {
	head, err := w.r.Peek(12)
	if err != nil || string(head[0:4]) != "RIFF" || string(head[8:12]) != "WAVE" {
		return nil
	}
	if _, err := w.r.Discard(12); err != nil {
		return err
	}
	for {
		chunk, err := w.r.Peek(8)
		if err != nil {
			return err
		}
		id := string(chunk[0:4])
		size := int(binary.LittleEndian.Uint32(chunk[4:8]))
		if _, err := w.r.Discard(8); err != nil {
			return err
		}
		if id == "data" {
			return nil
		}
		if _, err := w.r.Discard(size + size%2); err != nil {
			return err
		}
	}
}

type readCloser struct {
	io.Reader
	io.Closer
}

func NewReadCloser(r io.Reader, c io.Closer) io.ReadCloser {
	return readCloser{Reader: r, Closer: c}
}

type resamplingReader struct {
	src   io.Reader
	rs    *resample.Resampler
	in    []byte
	carry int
	out   []byte
	tail  []int16
	off   int
	err   error
}

func ResampleReader(src io.Reader, inRate, outRate int) io.Reader {
	if inRate <= 0 || outRate <= 0 || inRate == outRate {
		return src
	}
	rs, err := resample.New(inRate, outRate)
	if err != nil {
		return src
	}
	return &resamplingReader{src: src, rs: rs, in: make([]byte, 8192)}
}

func (r *resamplingReader) Read(p []byte) (int, error) {
	for r.off == len(r.out) {
		if r.err != nil {
			return 0, r.err
		}
		r.out, r.off = r.out[:0], 0
		n, err := r.src.Read(r.in[r.carry:])
		n += r.carry
		even := n &^ 1
		r.out = r.rs.ProcessBytes(r.out, r.in[:even])
		r.carry = n - even
		if r.carry == 1 {
			r.in[0] = r.in[even]
		}
		if err != nil {
			r.err = err
			if errors.Is(err, io.EOF) {
				r.tail = r.rs.Flush(r.tail[:0])
				for _, v := range r.tail {
					r.out = binary.LittleEndian.AppendUint16(r.out, uint16(v))
				}
			}
		}
	}
	n := copy(p, r.out[r.off:])
	r.off += n
	return n, nil
}
