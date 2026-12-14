package tts

import (
	"regexp"
	"strconv"
	"strings"
)

type TextFilter interface {
	Filter(text string) string
	Reset()
}

type MarkdownFilter struct{}

const (
	mdHoldOpen  = "\ue001"
	mdHoldClose = "\ue002"
)

var (
	mdEscape     = regexp.MustCompile("\\\\([!-/:-@\\[-`{-~])")
	mdBlockquote = regexp.MustCompile(`(?m)^(?:>[ \t]?)*>[ \t]`)
	mdQuoteLines = regexp.MustCompile(`(?m)^(?:>[ \t]?)*>(?:[ \t]|$)`)
	mdHeading    = regexp.MustCompile(`(?m)^#{1,6}(?:[ \t]+#+|[ \t]+(.*?)??(?:[ \t]+#+)?)[ \t]*(\r?)$`)
	mdLink       = regexp.MustCompile(`\[([^\]]*)\]\([^)]*\)`)
	mdRule       = regexp.MustCompile(`(?m)^[ \t]*(?:-(?:[ \t]*-){2,}|\*(?:[ \t]*\*){2,}|_(?:[ \t]*_){2,})[ \t]*$\n?`)
	mdBullet     = regexp.MustCompile(`(?m)^([ \t]*)[-+*][ \t]+(\S)`)
	mdBold       = regexp.MustCompile(`__(\S(?:.*?\S)?)__`)
	mdItalic     = regexp.MustCompile(`\b_(\S(?:.*?\S)?)_\b`)
	mdHeld       = regexp.MustCompile(mdHoldOpen + `(\d+)` + mdHoldClose)
	mdEmph       = strings.NewReplacer("**", "", "__", "", "~~", "", "`", "", "*", "")
)

func (MarkdownFilter) Filter(text string) string {
	if !strings.ContainsAny(text, "*_`#[~-+>\\") {
		return text
	}
	var held []string
	hold := func(s string) string {
		held = append(held, s)
		return mdHoldOpen + strconv.Itoa(len(held)-1) + mdHoldClose
	}
	text = holdCode(text, hold)
	text = mdEscape.ReplaceAllStringFunc(text, func(m string) string { return hold(m[1:]) })
	if strings.Contains(text, "\n") {
		text = mdQuoteLines.ReplaceAllString(text, "")
	} else {
		text = mdBlockquote.ReplaceAllString(text, "")
	}
	text = mdHeading.ReplaceAllString(text, "$1$2")
	text = mdLink.ReplaceAllString(text, "$1")
	text = mdRule.ReplaceAllString(text, "")
	text = mdBullet.ReplaceAllString(text, "$1$2")
	text = mdBold.ReplaceAllString(text, "$1")
	text = mdItalic.ReplaceAllString(text, "$1")
	text = mdEmph.Replace(text)
	return mdHeld.ReplaceAllStringFunc(text, func(m string) string {
		if i, err := strconv.Atoi(m[len(mdHoldOpen) : len(m)-len(mdHoldClose)]); err == nil && i < len(held) {
			return held[i]
		}
		return m
	})
}

func backtickRun(text string, i int) int {
	n := 0
	for i+n < len(text) && text[i+n] == '`' {
		n++
	}
	return n
}

func holdCode(text string, hold func(string) string) string {
	var out strings.Builder
	for i := 0; i < len(text); {
		n := backtickRun(text, i)
		if n == 0 {
			out.WriteByte(text[i])
			i++
			continue
		}
		closer := -1
		if n <= 2 {
			for j := i + n + 1; j < len(text); {
				if m := backtickRun(text, j); m == 0 {
					j++
				} else if m == n {
					closer = j
					break
				} else {
					j += m
				}
			}
		}
		if closer < 0 {
			out.WriteString(text[i : i+n])
			i += n
			continue
		}
		out.WriteString(hold(text[i+n : closer]))
		i = closer + n
	}
	return out.String()
}

func (MarkdownFilter) Reset() {}

type forkableFilter interface {
	ForkFilter() interface {
		Filter(text string) string
		Reset()
	}
}

func (b *Base) AddFilters(filters ...TextFilter) {
	b.settingsMu.Lock()
	defer b.settingsMu.Unlock()
	next := make([]TextFilter, 0, len(b.opts.Filters)+len(filters))
	next = append(next, b.opts.Filters...)
	b.opts.Filters = append(next, forkFilters(filters)...)
}

func forkFilters(filters []TextFilter) []TextFilter {
	out := make([]TextFilter, len(filters))
	for i, f := range filters {
		if fk, ok := f.(forkableFilter); ok {
			out[i] = fk.ForkFilter()
		} else {
			out[i] = f
		}
	}
	return out
}

func (b *Base) filters() []TextFilter {
	b.settingsMu.RLock()
	defer b.settingsMu.RUnlock()
	return b.opts.Filters
}

func (b *Base) resetFilters() {
	for _, f := range b.filters() {
		f.Reset()
	}
}
