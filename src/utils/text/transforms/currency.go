package transforms

import (
	"regexp"
	"strconv"
	"strings"
	"unicode"
)

type money struct {
	whole  uint64
	frac   string
	scales string
	end    int
}

var (
	moneyAmountRe = regexp.MustCompile(`^(` + amountPattern + `|)(?:\.(\d+))?`)
	moneyDashRe   = regexp.MustCompile(`^(?:[-–]|\s[-–]\s|\s+(?i:to)\s+)`)
)

func ExpandCurrency(loc *Locale) Transform {
	l := orDefault(loc)
	bySymbol := map[string]*Currency{}
	var prefixes, suffixes []string
	for i := range l.Currencies {
		c := &l.Currencies[i]
		for _, s := range c.Symbols {
			bySymbol[s] = c
			prefixes = append(prefixes, s)
		}
		for _, s := range c.SuffixSymbols {
			bySymbol[s] = c
			suffixes = append(suffixes, s)
		}
	}
	if len(prefixes) == 0 {
		return Func(func(text string) string { return text })
	}
	names := map[*Currency]map[string]bool{}
	for i := range l.Currencies {
		c := &l.Currencies[i]
		names[c] = map[string]bool{}
		for _, other := range []*Locale{l, EnUS, HiIN} {
			for _, oc := range other.Currencies {
				if sharesSymbol(c, &oc) {
					names[c][strings.ToLower(oc.Singular)] = true
					names[c][strings.ToLower(oc.Plural)] = true
				}
			}
		}
	}
	syms := alternation(prefixes)
	prefixRe := regexp.MustCompile(`([-−]?)(` + syms + `)`)
	symbolRe := regexp.MustCompile(`^(?:` + syms + `)`)
	var suffixRe *regexp.Regexp
	if len(suffixes) > 0 {
		suffixRe = regexp.MustCompile(`\b(` + amountPattern + `)(?:\.(\d+))?\s*(` + alternation(suffixes) + `)\b`)
	}
	symbolAt := func(s string, i int) (*Currency, int) {
		sym := symbolRe.FindString(s[i:])
		if sym == "" {
			return nil, 0
		}
		if unicode.IsLetter(runeAt(s, i)) && (isWordRune(runeBefore(s, i)) || unicode.IsLetter(runeAt(s, i+len(sym)))) {
			return nil, 0
		}
		return bySymbol[sym], i + len(sym)
	}
	return Func(func(text string) string {
		text = rewrite(prefixRe, text, func(s string, m []int) (string, int, bool) {
			c, i := symbolAt(s, m[4])
			if c == nil {
				return "", 0, false
			}
			lead := ""
			if m[3] > m[2] {
				lead = s[m[2]:m[3]]
				if minusAt(s, m[0]) {
					lead = l.Minus + " "
				}
			}
			i = skipSpace(s, i)
			if strings.HasPrefix(s[i:], "-") {
				lead = l.Minus + " "
				i = skipSpace(s, i+1)
			}
			first, ok := l.moneyAt(s, i)
			if !ok {
				return "", 0, false
			}
			spoken, end := l.moneyText(c, first), first.end
			if d := moneyDashRe.FindStringIndex(s[end:]); d != nil {
				at := end + d[1]
				dash := s[end:at]
				sc, j := symbolAt(s, at)
				shared := sc == nil
				if !shared {
					at = skipSpace(s, j)
				}
				second, ok := l.moneyAt(s, at)
				var ranged bool
				switch {
				case !ok || (sc != nil && sc != c):
				case !shared:
					ranged = true
				case dash == "-" || dash == "–":
					ranged = !notAPrice(s, second.end) && (first.scales != "" && second.scales != "" || first.scales == "" && second.greater(first))
				default:
					ranged = strings.EqualFold(strings.TrimSpace(dash), "to") && first.scales == "" && second.scales != ""
				}
				if ranged {
					spoken, end = l.moneyRange(c, first, second), second.end
				}
			}
			if first.scales == "" && end == first.end {
				for _, suffix := range l.AmountSuffixes {
					if strings.HasPrefix(s[end:], suffix) {
						end += len(suffix)
						break
					}
				}
			}
			if word, wordEnd := letterRun(s, skipSpace(s, end)); names[c][strings.ToLower(word)] && !isWordRune(runeAt(s, wordEnd)) {
				end = wordEnd
			}
			spoken = lead + spoken
			if unicode.IsLetter(runeBefore(s, m[0])) && lead == "" {
				spoken = " " + spoken
			}
			return spoken, end, true
		})
		if suffixRe == nil {
			return text
		}
		return rewrite(suffixRe, text, func(s string, m []int) (string, int, bool) {
			c := bySymbol[group(s, m, 3)]
			whole, ok := parseWhole(group(s, m, 1))
			if c == nil || !ok {
				return "", 0, false
			}
			return l.money(c, whole, group(s, m, 2)), m[1], true
		})
	})
}

func (l *Locale) moneyAt(s string, i int) (money, bool) {
	m := moneyAmountRe.FindStringSubmatchIndex(s[i:])
	if m == nil || m[1] == 0 {
		return money{}, false
	}
	wholeText, frac := group(s[i:], m, 1), group(s[i:], m, 2)
	end := i + m[1]
	if frac == "" && wholeText == "" {
		return money{}, false
	}
	if r := runeAt(s, end); isDigit(r) || (r == '.' && isDigit(runeAt(s, end+1))) {
		return money{}, false
	}
	if wholeText == "" {
		wholeText = "0"
	}
	whole, ok := parseWhole(wholeText)
	if !ok {
		return money{}, false
	}
	a := money{whole: whole, frac: frac, end: end}
	for {
		scale, scaleEnd := l.scaleAfter(s, a.end)
		if scale == "" {
			break
		}
		a.scales = strings.TrimSpace(a.scales + " " + scale)
		a.end = scaleEnd
	}
	if isWordRune(runeAt(s, a.end)) {
		return money{}, false
	}
	return a, true
}

var notAPriceRe = regexp.MustCompile(`^(?:\s*%|[.,/:]\d|[-–]\w)`)

func notAPrice(s string, end int) bool {
	return notAPriceRe.MatchString(s[end:])
}

func (a money) greater(b money) bool {
	if a.whole != b.whole {
		return a.whole > b.whole
	}
	return strings.TrimRight(a.frac, "0") > strings.TrimRight(b.frac, "0")
}

func (l *Locale) moneyText(c *Currency, a money) string {
	if a.scales != "" {
		return l.decimal(a.whole, strings.TrimRight(a.frac, "0")) + " " + a.scales + " " + c.Plural
	}
	return l.money(c, a.whole, a.frac)
}

func (l *Locale) moneyRange(c *Currency, low, high money) string {
	switch {
	case low.scales != "":
		return l.moneyText(c, low) + l.RangeJoin + l.moneyText(c, high)
	case high.scales != "":
		return l.decimal(low.whole, strings.TrimRight(low.frac, "0")) + l.RangeJoin + l.moneyText(c, high)
	case low.frac == "" && high.frac == "":
		return l.Cardinal(low.whole) + l.RangeJoin + l.money(c, high.whole, "")
	}
	return l.money(c, low.whole, low.frac) + l.RangeJoin + l.money(c, high.whole, high.frac)
}

func (l *Locale) money(c *Currency, whole uint64, frac string) string {
	spoken := l.Cardinal(whole) + " " + plural(whole, c.Singular, c.Plural)
	if frac != "" && c.MinorSingular != "" {
		minor, _ := strconv.ParseUint((frac + "0")[:2], 10, 64)
		if minor == 0 && strings.Trim(frac, "0") != "" {
			return l.decimal(whole, strings.TrimRight(frac, "0")) + " " + c.Plural
		}
		if minor > 0 {
			minorText := l.Cardinal(minor) + " " + plural(minor, c.MinorSingular, c.MinorPlural)
			if whole == 0 && l.OmitZeroMajor {
				return minorText
			}
			spoken += l.MinorJoin + minorText
		}
	}
	return spoken
}

func (l *Locale) scaleAfter(s string, end int) (string, int) {
	if word, wordEnd := letterRun(s, end); word != "" {
		if scale, ok := l.ScaleAbbreviations[strings.ToLower(word)]; ok {
			return scale, wordEnd
		}
		return "", 0
	}
	i := end
	for i < len(s) && unicode.IsSpace(runeAt(s, i)) {
		i += len(string(runeAt(s, i)))
	}
	if i == end {
		return "", 0
	}
	word, wordEnd := letterRun(s, i)
	if word == "" {
		return "", 0
	}
	key := nuktaForms.Replace(strings.ToLower(word))
	if scale, ok := l.ScaleWords[key]; ok {
		return scale, wordEnd
	}
	for w := range l.ScaleWords {
		if strings.EqualFold(w, key) {
			return key, wordEnd
		}
	}
	if scale, ok := l.ScaleAbbreviations[key]; ok && len(key) > 1 {
		return scale, wordEnd
	}
	return "", 0
}

func letterRun(s string, i int) (string, int) {
	j := i
	for j < len(s) {
		r := runeAt(s, j)
		if !unicode.IsLetter(r) && !unicode.IsMark(r) {
			break
		}
		j += len(string(r))
	}
	return s[i:j], j
}

func plural(n uint64, singular, pluralForm string) string {
	if n == 1 {
		return singular
	}
	return pluralForm
}

func sharesSymbol(a, b *Currency) bool {
	for _, x := range a.Symbols {
		for _, y := range b.Symbols {
			if x == y {
				return true
			}
		}
	}
	return false
}
