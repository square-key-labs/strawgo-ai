package transforms

import (
	"regexp"
	"strconv"
	"strings"
)

const DefaultDigitCutoff = 2025

const amountPattern = `\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+`

var numberRe = regexp.MustCompile(`([-−–]?)(\b(?:` + amountPattern + `)|)(?:\.(\d+))?\b`)

func ExpandNumbers(loc *Locale, digitCutoff int) Transform {
	l := orDefault(loc)
	return Func(func(text string) string {
		return rewrite(numberRe, text, func(s string, m []int) (string, int, bool) {
			whole := group(s, m, 2)
			frac := group(s, m, 3)
			start, signStart, prefix := m[4], m[0], ""
			if whole == "" && !missingZero(s, start, frac) {
				if frac == "" {
					return "", 0, false
				}
				start++
				prefix, signStart, whole, frac = s[m[0]:start], start, frac, ""
			}
			if structured(s, start, m[1]) {
				return "", 0, false
			}
			if whole == "" {
				whole = "0"
			}
			if frac == "" && len(whole) == 1 && l.inSpelledDigits(s, start, m[1]) {
				return "", 0, false
			}
			if span, spanEnd, ok := l.yearSpan(s, m[0], start, m[1], whole, frac); ok {
				return span, spanEnd, true
			}
			sign := prefix + l.sign(s, signStart, start)
			if numberRange(s, signStart, start, m[1]) {
				sign = l.RangeJoin
			} else if s[signStart:start] == "–" {
				sign = "–"
			}
			n, ok := parseWhole(whole)
			leadingZero := len(whole) > 1 && whole[0] == '0' && !(frac == "" && n >= 1 && n <= 31 && l.nextToMonth(s, start, m[1]))
			aboveCutoff := digitCutoff > 0 && n > uint64(digitCutoff) && !strings.Contains(whole, ",")
			if !ok || aboveCutoff || leadingZero {
				out := l.spellDigits(whole)
				if frac != "" {
					out += " " + l.Point + " " + l.spellDigits(frac)
				}
				return sign + out, m[1], true
			}
			return sign + l.decimal(n, frac), m[1], true
		})
	})
}

func (l *Locale) sign(s string, start, digits int) string {
	if start == digits {
		return ""
	}
	if !minusAt(s, start) {
		return s[start:digits]
	}
	return l.Minus + " "
}

func minusAt(s string, i int) bool {
	r := runeBefore(s, i)
	return !isWordRune(r) && !strings.ContainsRune(".,/+%", r)
}

func missingZero(s string, dot int, frac string) bool {
	r := runeBefore(s, dot)
	return frac != "" && !isWordRune(r) && r != '.'
}

func structured(s string, start, end int) bool {
	before, after := runeBefore(s, start), runeAt(s, end)
	switch {
	case before == '/' || after == '/':
		return true
	case before == ':' && isDigit(runeBefore(s, start-1)), after == ':' && isDigit(runeAt(s, end+1)):
		return true
	case before == '.' && isDigit(runeBefore(s, start-1)):
		return true
	case after == '.' && isDigit(runeAt(s, end+1)):
		return true
	}
	return false
}

func (l *Locale) inSpelledDigits(s string, start, end int) bool {
	lone := func(i int) bool {
		return i >= 0 && isDigit(runeAt(s, i)) && !isWordRune(runeBefore(s, i)) && !isWordRune(runeAt(s, i+1))
	}
	if start >= 2 && s[start-1] == ' ' && lone(start-2) {
		return true
	}
	if end+1 < len(s) && s[end] == ' ' && lone(end+1) {
		return true
	}
	point := " " + l.Point + " "
	return strings.HasSuffix(s[:start], point) && lone(start-len(point)-1)
}

func (l *Locale) nextToMonth(s string, start, end int) bool {
	after, _ := letterRun(s, len(s)-len(strings.TrimLeft(s[end:], " ")))
	before := strings.TrimRight(s[:start], " ")
	i := len(before)
	for i > 0 && isWordRune(runeBefore(before, i)) {
		i -= len(string(runeBefore(before, i)))
	}
	return l.isMonth(after) || l.isMonth(before[i:])
}

func (l *Locale) isMonth(word string) bool {
	if word == "" {
		return false
	}
	for _, m := range append(l.Months[:], englishMonths[:]...) {
		if strings.EqualFold(word, m) || (len(word) >= 3 && len(m) > 3 && strings.EqualFold(word, m[:3])) {
			return true
		}
	}
	return false
}

var yearSpanRe = regexp.MustCompile(`^[-–](\d{4}|\d{2})\b`)

func (l *Locale) yearSpan(s string, matchStart, start, end int, whole, frac string) (string, int, bool) {
	y, _ := strconv.Atoi(whole)
	if matchStart != start || frac != "" || len(whole) != 4 || y < 1100 || y > 2099 || !rangeStart(s, start) {
		return "", 0, false
	}
	m := yearSpanRe.FindStringSubmatchIndex(s[end:])
	if m == nil || numberContinues(s, end+m[1]) {
		return "", 0, false
	}
	second := group(s[end:], m, 1)
	n, _ := strconv.Atoi(second)
	spoken := l.year(n)
	if len(second) == 2 {
		spoken = l.Below100[n]
	}
	return l.year(y) + l.RangeJoin + spoken, end + m[1], true
}

func numberContinues(s string, end int) bool {
	r := runeAt(s, end)
	return (r == '-' || r == '–' || r == '.' || r == ',' || r == '/' || r == ':') && isDigit(runeAt(s, end+len(string(r))))
}

func numberRange(s string, dash, start, end int) bool {
	if dash == start || !isDigit(runeBefore(s, dash)) {
		return false
	}
	low := dash
	for isDigit(runeBefore(s, low)) || runeBefore(s, low) == ',' {
		low--
	}
	if !rangeStart(s, low) || dash-low == 3 && end-start == 4 {
		return false
	}
	return !numberContinues(s, end)
}
