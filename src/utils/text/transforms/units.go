package transforms

import (
	"regexp"
	"sort"
	"strings"
	"unicode"
)

var ambiguousUnits = []string{"in", "m", "g", "l", "L"}

var unitQuantityRe = regexp.MustCompile(`([-−]?)(\d+(?:,\d+)*(?:\.\d+)?|\.\d+)`)

var unitDashRe = regexp.MustCompile(`^(?:[-–]|\s[-–]\s)(?:([-−])\s*)?`)

type unitTail struct {
	unit  Unit
	per   string
	scale string
	end   int
}

func ExpandUnits(loc *Locale) Transform {
	l := orDefault(loc)
	if len(l.Units) == 0 {
		return Func(func(text string) string { return text })
	}
	var all, plain, per []string
	for u := range l.Units {
		all = append(all, u)
		if !isAmbiguousUnit(u) {
			plain = append(plain, u)
		}
	}
	for p := range l.PerUnits {
		per = append(per, p)
	}
	rateRe := regexp.MustCompile(`(?i)^\s*(` + alternation(all) + `)\s*/\s*(` + alternation(per) + `)\b`)
	plainRe := regexp.MustCompile(`(?i)^\s*(` + alternation(plain) + `)\b`)
	ambiguousRe := regexp.MustCompile(`^(` + alternation(ambiguousUnits) + `)\b`)

	tailAt := func(s string, i int) (unitTail, bool) {
		if t, ok := l.degreeTail(s, i); ok {
			return t, true
		}
		if m := rateRe.FindStringSubmatchIndex(s[i:]); m != nil && len(per) > 0 {
			return unitTail{unit: l.Units[strings.ToLower(group(s[i:], m, 1))], per: l.PerUnits[strings.ToLower(group(s[i:], m, 2))], end: i + m[1]}, true
		}
		if m := plainRe.FindStringSubmatchIndex(s[i:]); m != nil {
			return unitTail{unit: l.Units[strings.ToLower(group(s[i:], m, 1))], end: i + m[1]}, true
		}
		if m := ambiguousRe.FindStringSubmatchIndex(s[i:]); m != nil {
			return unitTail{unit: l.Units[strings.ToLower(group(s[i:], m, 1))], end: i + m[1]}, true
		}
		return unitTail{}, false
	}
	number := func(s string, start, end int) (string, bool) {
		n := s[start:end]
		if n[0] != '.' {
			return n, true
		}
		return "0" + n, missingZero(s, start, n[1:])
	}

	return Func(func(text string) string {
		return rewrite(unitQuantityRe, text, func(s string, m []int) (string, int, bool) {
			first, ok := number(s, m[4], m[5])
			if !ok {
				if tail, has := tailAt(s, m[5]); has {
					return s[m[0]:m[4]+1] + first[2:] + " " + l.unitWords(first[2:], tail), tail.end, true
				}
				return "", 0, false
			}
			firstTail, hasTail := tailAt(s, m[5])
			end := m[5]
			if hasTail {
				end = firstTail.end
			}
			if rangeStart(s, m[0]) {
				if d := unitDashRe.FindStringSubmatchIndex(s[end:]); d != nil {
					if q := unitQuantityRe.FindStringSubmatchIndex(s[end+d[1]:]); q != nil && q[0] == 0 && q[3] == q[2] {
						at := end + d[1]
						second, ok := number(s, at+q[4], at+q[5])
						if secondTail, has := tailAt(s, at+q[5]); ok && has {
							spoken := l.signWord(group(s, m, 1)) + first
							if hasTail {
								spoken += " " + l.unitWords(first, firstTail)
							}
							spoken += l.RangeJoin + l.signWord(group(s[end:], d, 1)) + second + " " + l.unitWords(second, secondTail)
							return spoken, secondTail.end, true
						}
					}
				}
			}
			if !hasTail {
				return "", 0, false
			}
			return l.sign(s, m[0], m[4]) + first + " " + l.unitWords(first, firstTail), end, true
		})
	})
}

func (l *Locale) signWord(sign string) string {
	if sign == "" {
		return ""
	}
	return l.Minus + " "
}

func (l *Locale) degreeTail(s string, i int) (unitTail, bool) {
	if l.Degree.Plural == "" {
		return unitTail{}, false
	}
	j := skipSpace(s, i)
	if !strings.HasPrefix(s[j:], "°") {
		return unitTail{}, false
	}
	j += len("°")
	k := skipSpace(s, j)
	if scale, ok := l.DegreeScales[unicode.ToLower(runeAt(s, k))]; ok && !isASCIILetter(runeAt(s, k+1)) {
		return unitTail{unit: l.Degree, scale: scale, end: k + 1}, true
	}
	if r := runeAt(s, j); isASCIILetter(r) || isDigit(r) {
		return unitTail{}, false
	}
	return unitTail{unit: l.Degree, end: j}, true
}

func (l *Locale) unitWords(number string, t unitTail) string {
	w := t.unit.Plural
	if number == "1" {
		w = t.unit.Singular
	}
	if t.scale != "" {
		w += " " + t.scale
	}
	if t.per != "" {
		w += " " + t.per
	}
	return w
}

func skipSpace(s string, i int) int {
	for i < len(s) && unicode.IsSpace(runeAt(s, i)) {
		i += len(string(runeAt(s, i)))
	}
	return i
}

func isASCIILetter(r rune) bool {
	return r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z'
}

func isAmbiguousUnit(u string) bool {
	for _, a := range ambiguousUnits {
		if a == u {
			return true
		}
	}
	return false
}

func alternation(words []string) string {
	sorted := append([]string(nil), words...)
	sort.SliceStable(sorted, func(i, j int) bool {
		if len(sorted[i]) != len(sorted[j]) {
			return len(sorted[i]) > len(sorted[j])
		}
		return sorted[i] < sorted[j]
	})
	quoted := make([]string, len(sorted))
	for i, w := range sorted {
		quoted[i] = regexp.QuoteMeta(w)
	}
	return strings.Join(quoted, "|")
}
