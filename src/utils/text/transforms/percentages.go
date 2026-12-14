package transforms

import (
	"regexp"
	"strings"
)

var (
	percentRe      = regexp.MustCompile(`([-−]?)(` + amountPattern + `|)(?:\.(\d+))?[\s\p{Zs}]*%`)
	percentRangeRe = regexp.MustCompile(`\d[\d,]*(?:\.\d+)?(?:\s*%)?(?:[-–]|\s[-–]\s)`)
	percentAfterRe = regexp.MustCompile(`^\d[\d,]*(?:\.\d+)?\s*%`)
)

func ExpandPercentages(loc *Locale) Transform {
	return expandPercentages(orDefault(loc), false)
}

func ExpandPercentagesReadingZeros(loc *Locale) Transform {
	return expandPercentages(orDefault(loc), true)
}

func expandPercentages(l *Locale, readZeros bool) Transform {
	return Func(func(text string) string {
		text = rewrite(percentRangeRe, text, func(s string, m []int) (string, int, bool) {
			if !rangeStart(s, m[0]) || !percentAfterRe.MatchString(s[m[1]:]) {
				return "", 0, false
			}
			return strings.TrimRight(strings.TrimRight(s[m[0]:m[1]], " -–"), " ") + l.RangeJoin, m[1], true
		})
		return rewrite(percentRe, text, func(s string, m []int) (string, int, bool) {
			whole, frac := group(s, m, 2), group(s, m, 3)
			lead := ""
			switch {
			case whole != "":
				lead = l.sign(s, m[0], m[4])
			case missingZero(s, m[4], frac):
				lead, whole = l.sign(s, m[0], m[4]), "0"
			case frac != "":
				lead, whole, frac = s[m[0]:m[4]+1], frac, ""
			default:
				return "", 0, false
			}
			n, ok := parseWhole(whole)
			if !ok {
				return "", 0, false
			}
			if !readZeros {
				frac = strings.TrimRight(frac, "0")
			}
			return lead + l.decimal(n, frac) + " " + l.Percent, m[1], true
		})
	})
}

func rangeStart(s string, i int) bool {
	r := runeBefore(s, i)
	return !isWordRune(r) && !strings.ContainsRune(".,-–−", r)
}
