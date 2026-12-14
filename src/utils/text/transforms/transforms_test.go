package transforms

import (
	"regexp"
	"testing"
)

type tcase struct {
	in, want string
}

func run(t *testing.T, name string, tr Transform, cases []tcase) {
	t.Helper()
	for _, c := range cases {
		if got := tr.Transform(c.in); got != c.want {
			t.Errorf("%s(%q) = %q, want %q", name, c.in, got, c.want)
		}
	}
}

func TestCardinal(t *testing.T) {
	tests := []struct {
		loc  *Locale
		n    uint64
		want string
	}{
		{EnUS, 0, "zero"},
		{EnUS, 42, "forty-two"},
		{EnUS, 101, "one hundred and one"},
		{EnUS, 1001, "one thousand and one"},
		{EnUS, 1234, "one thousand, two hundred and thirty-four"},
		{EnUS, 1000000, "one million"},
		{EnUS, 1000100, "one million, one hundred"},
		{EnIN, 150000, "one lakh fifty thousand"},
		{EnIN, 100005, "one lakh and five"},
		{EnIN, 12345678, "one crore twenty-three lakh forty-five thousand six hundred and seventy-eight"},
		{EnIN, 12340000000, "one thousand two hundred and thirty-four crore"},
		{HiIN, 0, "शून्य"},
		{HiIN, 99, "निन्यानवे"},
		{HiIN, 250, "दो सौ पचास"},
		{HiIN, 150000, "एक लाख पचास हज़ार"},
		{HiIN, 25000000, "दो करोड़ पचास लाख"},
		{HiIN, 2026, "दो हज़ार छब्बीस"},
		{HiIN, 44, "चौवालीस"},
		{HiIN, 79, "उनासी"},
		{HiIN, 87, "सतासी"},
		{HiIN, 88, "अठासी"},
		{HiIN, 95, "पचानवे"},
		{HiIN, 1999, "एक हज़ार नौ सौ निन्यानवे"},
	}
	for _, tt := range tests {
		if got := tt.loc.Cardinal(tt.n); got != tt.want {
			t.Errorf("%s Cardinal(%d) = %q, want %q", tt.loc.Tag, tt.n, got, tt.want)
		}
	}
}

func TestHindiNumberTableIsComplete(t *testing.T) {
	seen := map[string]int{}
	for i, w := range HiIN.Below100 {
		if w == "" {
			t.Fatalf("missing Hindi word for %d", i)
		}
		if j, dup := seen[w]; dup {
			t.Fatalf("Hindi word %q used for %d and %d", w, j, i)
		}
		seen[w] = i
	}
}

func TestExpandPhoneNumbers(t *testing.T) {
	run(t, "en-US", ExpandPhoneNumbers(EnUS), []tcase{
		{"Call 123-456-7890 now", "Call 1 2 3 4 5 6 7 8 9 0 now"},
		{"Call (123) 456-7890.", "Call 1 2 3 4 5 6 7 8 9 0."},
		{"Call +1 123 456 7890", "Call 1 1 2 3 4 5 6 7 8 9 0"},
		{"Call 9876543210", "Call 9 8 7 6 5 4 3 2 1 0"},
		{"Order 123456789012 shipped", "Order 123456789012 shipped"},
		{"Nothing to read here.", "Nothing to read here."},
	})
	run(t, "en-IN", ExpandPhoneNumbers(EnIN), []tcase{
		{"Call 9876543210", "Call 9 8 7 6 5 4 3 2 1 0"},
		{"Call +91 98765 43210 today", "Call 9 1 9 8 7 6 5 4 3 2 1 0 today"},
		{"Call +91-9876543210", "Call 9 1 9 8 7 6 5 4 3 2 1 0"},
		{"Call 09876543210", "Call 0 9 8 7 6 5 4 3 2 1 0"},
		{"Call 98765-43210", "Call 9 8 7 6 5 4 3 2 1 0"},
		{"Office 080-2345 6789", "Office 0 8 0 2 3 4 5 6 7 8 9"},
		{"Toll free 1800 123 4567", "Toll free 1 8 0 0 1 2 3 4 5 6 7"},
		{"Pay 50000 now", "Pay 50000 now"},
	})
	run(t, "hi-IN", ExpandPhoneNumbers(HiIN), []tcase{
		{"नंबर 9876543210 है", "नंबर नौ आठ सात छह पाँच चार तीन दो एक शून्य है"},
	})
}

func TestSpellCodes(t *testing.T) {
	run(t, "en-US", SpellCodes(EnUS), []tcase{
		{"Your OTP is 482916.", "Your OTP is 4 8 2 9 1 6."},
		{"Your verification code: 482 916", "Your verification code: 4 8 2 9 1 6"},
		{"Order ID ORD-4521-XY has shipped", "Order ID O R D 4 5 2 1 X Y has shipped"},
		{"Your account number ending in 4321 is active", "Your account number ending in 4 3 2 1 is active"},
		{"Order #4521 is ready", "Order #4 5 2 1 is ready"},
		{"Use code SAVE20 at checkout", "Use code S A V E 2 0 at checkout"},
		{"Your PIN code is 560001", "Your PIN code is 5 6 0 0 0 1"},
		{"The code is ready", "The code is ready"},
		{"I will order 25 items", "I will order 25 items"},
		{"Use barcode 123456", "Use barcode 123456"},
		{"Your OTP is 4 8 2 9 1 6.", "Your OTP is 4 8 2 9 1 6."},
	})
	run(t, "hi-IN", SpellCodes(HiIN), []tcase{
		{"आपका OTP 482916 है", "आपका OTP चार आठ दो नौ एक छह है"},
		{"आपका ओटीपी 4821 है", "आपका ओटीपी चार आठ दो एक है"},
	})
}

func TestSpellMatches(t *testing.T) {
	tr := SpellMatches(EnUS, regexp.MustCompile(`\bCUST-\d{6}\b`), regexp.MustCompile(`member (\d{8})`))
	run(t, "patterns", tr, []tcase{
		{"Ticket CUST-004213 opened", "Ticket C U S T 0 0 4 2 1 3 opened"},
		{"for member 12345678 today", "for member 1 2 3 4 5 6 7 8 today"},
		{"for member 1234 today", "for member 1234 today"},
	})
}

func TestExpandCurrency(t *testing.T) {
	run(t, "en-US", ExpandCurrency(EnUS), []tcase{
		{"$12.50", "twelve dollars and fifty cents"},
		{"$1", "one dollar"},
		{"£1.01", "one pound and one penny"},
		{"¥500", "five hundred yen"},
		{"$1,000.50", "one thousand dollars and fifty cents"},
		{"$5.500", "five dollars and fifty cents"},
		{"$3.567", "three dollars and fifty-six cents"},
		{"We raised $2.50 million", "We raised two point five million dollars"},
		{"$2.05 million", "two point zero five million dollars"},
		{"They raised $2.5m", "They raised two point five million dollars"},
		{"$500k", "five hundred thousand dollars"},
		{"€3.25 Trillion", "three point two five trillion euros"},
		{"$1.5x", "$1.5x"},
		{"$5mo", "$5mo"},
		{"US$5", "US five dollars"},
		{"₹1,50,000", "one hundred and fifty thousand rupees"},
		{"No money here.", "No money here."},
	})
	run(t, "en-IN", ExpandCurrency(EnIN), []tcase{
		{"₹1,50,000", "one lakh fifty thousand rupees"},
		{"Rs. 2.5 lakh", "two point five lakh rupees"},
		{"Rs.500/- only", "five hundred rupees only"},
		{"INR 10.50", "ten rupees and fifty paise"},
		{"Re. 1", "one rupee"},
		{"₹5cr", "five crore rupees"},
		{"₹2.5L", "two point five lakh rupees"},
		{"Pay 500 Rs. today", "Pay five hundred rupees. today"},
		{"$12.50", "twelve dollars and fifty cents"},
		{"Mrs. 500", "Mrs. 500"},
	})
	run(t, "hi-IN", ExpandCurrency(HiIN), []tcase{
		{"₹1,50,000", "एक लाख पचास हज़ार रुपये"},
		{"Rs. 2.5 lakh", "दो दशमलव पाँच लाख रुपये"},
		{"₹2.5 लाख", "दो दशमलव पाँच लाख रुपये"},
		{"₹3 करोड़", "तीन करोड़ रुपये"},
		{"₹1", "एक रुपया"},
		{"₹10.50", "दस रुपये और पचास पैसे"},
		{"₹0.75", "पचहत्तर पैसे"},
		{"₹0.01", "एक पैसा"},
		{"$12.50", "बारह डॉलर और पचास सेंट"},
	})
}

func TestNormalizeDates(t *testing.T) {
	run(t, "en-US", NormalizeDates(EnUS), []tcase{
		{"Due 12/03/2026", "Due December 3rd, twenty twenty-six"},
		{"Meeting on 2023-05-10", "Meeting on May 10th, twenty twenty-three"},
		{"Born on 1999-03-05", "Born on March 5th, nineteen ninety-nine"},
		{"Due 07/04/1905", "Due July 4th, nineteen oh-five"},
		{"Launch on 2005-01-02", "Launch on January 2nd, two thousand and five"},
		{"On 2023-05-11 and 2023-05-21", "On May 11th, twenty twenty-three and May 21st, twenty twenty-three"},
		{"Due 13/45/2023 now", "Due 13/45/2023 now"},
	})
	run(t, "en-IN", NormalizeDates(EnIN), []tcase{
		{"Due 12/03/2026", "Due 12th March twenty twenty-six"},
		{"Due 12.03.2026", "Due 12th March twenty twenty-six"},
		{"Due 31/02/2026", "Due 31/02/2026"},
	})
	run(t, "hi-IN", NormalizeDates(HiIN), []tcase{
		{"तारीख 12/03/2026", "तारीख बारह मार्च दो हज़ार छब्बीस"},
		{"जन्मतिथि 05/08/1999", "जन्मतिथि पाँच अगस्त उन्नीस सौ निन्यानवे"},
		{"1905-01-26", "छब्बीस जनवरी उन्नीस सौ पाँच"},
		{"01/01/2000", "एक जनवरी दो हज़ार"},
		{"01/01/1900", "एक जनवरी उन्नीस सौ"},
	})
}

func TestEmailToSpeech(t *testing.T) {
	run(t, "email", EmailToSpeech, []tcase{
		{"Contact user@example.com today", "Contact user at example dot com today"},
		{"Write to first.last-name+tag@my-mail.co.in", "Write to first dot last dash name plus tag at my dash mail dot co dot in"},
		{"No address here.", "No address here."},
	})
}

func TestExpandPercentages(t *testing.T) {
	run(t, "en-US", ExpandPercentages(EnUS), []tcase{
		{"50% off", "fifty percent off"},
		{"3.5% rate", "three point five percent rate"},
		{"1,500%", "one thousand, five hundred percent"},
		{"1,234.5%", "one thousand, two hundred and thirty-four point five percent"},
		{"2.50 %", "two point five percent"},
	})
	run(t, "hi-IN", ExpandPercentages(HiIN), []tcase{
		{"50% छूट", "पचास प्रतिशत छूट"},
	})
}

func TestExpandUnits(t *testing.T) {
	run(t, "en-US", ExpandUnits(EnUS), []tcase{
		{"Run 5km at 100kph", "Run 5 kilometers at 100 kilometers per hour"},
		{"Only 1km left", "Only 1 kilometer left"},
		{"1.0km away", "1.0 kilometers away"},
		{"100 MB file", "100 megabytes file"},
		{"Run 5m", "Run 5 meters"},
		{"Buy 2L of milk", "Buy 2 liters of milk"},
		{"1 in 5 people", "1 in 5 people"},
		{"We raised $5M", "We raised $5M"},
		{"Works on 5G networks", "Works on 5G networks"},
		{"3 GHz processor", "3 gigahertz processor"},
	})
	run(t, "hi-IN", ExpandUnits(HiIN), []tcase{
		{"5km दूर", "5km दूर"},
	})
}

func TestNormalizeAcronyms(t *testing.T) {
	run(t, "acronyms", NormalizeAcronyms, []tcase{
		{"Use the API or HTTP endpoint", "Use the A P I or H T T P endpoint"},
		{"NASA and I", "N A S A and I"},
		{"Nothing Here", "Nothing Here"},
	})
}

func TestExpandNumbers(t *testing.T) {
	run(t, "cutoff", ExpandNumbers(EnUS, DefaultDigitCutoff), []tcase{
		{"Room 42", "Room forty-two"},
		{"opens in 2026", "opens in 2 0 2 6"},
		{"2025", "two thousand and twenty-five"},
		{"3000.5 units", "3 0 0 0 point 5 units"},
		{"1.0", "one point zero"},
		{"0.50", "zero point five zero"},
		{"the 21st", "the 21st"},
		{"Call 9 8 7 6 now", "Call 9 8 7 6 now"},
		{"3 0 0 0 point 5 units", "3 0 0 0 point 5 units"},
		{"point 5 and 7 apples", "point five and seven apples"},
	})
	run(t, "no cutoff", ExpandNumbers(EnUS, 0), []tcase{
		{"9999", "nine thousand, nine hundred and ninety-nine"},
		{"3.5", "three point five"},
	})
	run(t, "en-IN", ExpandNumbers(EnIN, 0), []tcase{
		{"1,50,000 people", "one lakh fifty thousand people"},
	})
	run(t, "hi-IN", ExpandNumbers(HiIN, 99), []tcase{
		{"42 लोग", "बयालीस लोग"},
		{"2026", "दो शून्य दो छह"},
		{"2.5", "दो दशमलव पाँच"},
	})
}

func TestReplaceText(t *testing.T) {
	tr, err := ReplaceText(Replacement{`\bDr\.`, "Doctor"}, Replacement{`\bvs\b`, "versus"})
	if err != nil {
		t.Fatal(err)
	}
	run(t, "replace", tr, []tcase{{"Dr. Smith vs Dr. Jones", "Doctor Smith versus Doctor Jones"}})
	if _, err := ReplaceText(Replacement{`(`, ""}); err == nil {
		t.Fatal("invalid pattern accepted")
	}
}

func TestPronunciations(t *testing.T) {
	tr, unusable := Pronunciations(map[string]string{"Siobhan": "ʃəˈvɔːn", "New York": "nuː jɔːk", "New": "njuː", "Bad": ""}, SSMLPhoneme)
	if len(unusable) != 1 || unusable[0] != "Bad" {
		t.Fatalf("unusable = %v", unusable)
	}
	run(t, "pronunciations", tr, []tcase{
		{"Hi siobhan.", `Hi <phoneme alphabet="ipa" ph="ʃəˈvɔːn">siobhan</phoneme>.`},
		{"New Yorker", `<phoneme alphabet="ipa" ph="njuː">New</phoneme> Yorker`},
		{"Siobhan-like", "Siobhan-like"},
	})
}

func TestPronunciationsMatchUnicodeCaseVariants(t *testing.T) {
	tr, _ := Pronunciations(map[string]string{"iris": "aɪrɪs", "sun": "sʌn", "kelvin": "kɛlvɪn"}, func(word, ipa string) (string, bool) {
		return "<" + ipa + ">" + word + "</" + ipa + ">", true
	})
	run(t, "unicode case", tr, []tcase{
		{"iris", "<aɪrɪs>iris</aɪrɪs>"},
		{"IRIS", "<aɪrɪs>IRIS</aɪrɪs>"},
		{"İris", "<aɪrɪs>İris</aɪrɪs>"},
		{"ıris", "<aɪrɪs>ıris</aɪrɪs>"},
		{"sun", "<sʌn>sun</sʌn>"},
		{"ſun", "<sʌn>ſun</sʌn>"},
		{"Kelvin", "<kɛlvɪn>Kelvin</kɛlvɪn>"},
		{"Kelvin", "<kɛlvɪn>Kelvin</kɛlvɪn>"},
	})
}

func TestUnchangedText(t *testing.T) {
	for _, loc := range []*Locale{EnUS, EnIN, HiIN} {
		o := DefaultVoiceFormatterOptions(loc)
		o.ExpandNumbers = true
		f, err := NewVoiceFormatter(o)
		if err != nil {
			t.Fatal(err)
		}
		for _, in := range []string{"", "Hello, how can I help you today?", "नमस्ते, मैं आपकी कैसे मदद कर सकता हूँ?"} {
			if got := f.Transform(in); got != in {
				t.Errorf("%s: %q changed to %q", loc.Tag, in, got)
			}
		}
	}
}

func TestVoiceFormatter(t *testing.T) {
	tests := []struct {
		loc       *Locale
		in, want  string
		configure func(*VoiceFormatterOptions)
	}{
		{
			loc:  EnIN,
			in:   "Hi! Your OTP is 482916. Pay ₹1,50,000 by 12/03/2026 or call +91 98765 43210, or mail help@bank.in for a 5% discount.",
			want: "Hi! Your O T P is 4 8 2 9 1 6. Pay one lakh fifty thousand rupees by 12th March twenty twenty-six or call 9 1 9 8 7 6 5 4 3 2 1 0, or mail help at bank dot in for a five percent discount.",
		},
		{
			loc:  EnUS,
			in:   "Your balance is $42.50 and your 100 MB plan renews 2026-01-02 for USER@EXAMPLE.COM.",
			want: "Your balance is forty-two dollars and fifty cents and your 100 megabytes plan renews January 2nd, twenty twenty-six for U S E R at E X A M P L E dot C O M.",
		},
		{
			loc:  HiIN,
			in:   "आपका OTP 482916 है और बकाया ₹2.5 लाख है।",
			want: "आपका O T P चार आठ दो नौ एक छह है और बकाया दो दशमलव पाँच लाख रुपये है।",
		},
		{
			loc:  EnUS,
			in:   "Room 42 opens in 2026. Ask Dr. Lee.",
			want: "Room forty-two opens in 2 0 2 6. Ask Doctor Lee.",
			configure: func(o *VoiceFormatterOptions) {
				o.ExpandNumbers = true
				o.NumberDigitCutoff = DefaultDigitCutoff
				o.CustomReplacements = []Replacement{{`\bDr\.`, "Doctor"}}
			},
		},
		{
			loc:  EnIN,
			in:   "Your booking reference is AB12-CD34 and member 00123456 is linked.",
			want: "Your booking reference is A B 1 2 C D 3 4 and member 0 0 1 2 3 4 5 6 is linked.",
			configure: func(o *VoiceFormatterOptions) {
				o.CodePatterns = []*regexp.Regexp{regexp.MustCompile(`\b[A-Z]{2}\d{2}-[A-Z]{2}\d{2}\b`), regexp.MustCompile(`member (\d{8})`)}
			},
		},
	}
	for _, tt := range tests {
		o := DefaultVoiceFormatterOptions(tt.loc)
		if tt.configure != nil {
			tt.configure(&o)
		}
		f, err := NewVoiceFormatter(o)
		if err != nil {
			t.Fatal(err)
		}
		got := f.Transform(tt.in)
		if got != tt.want {
			t.Errorf("%s:\n got %q\nwant %q", tt.loc.Tag, got, tt.want)
		}
		if again := f.Transform(got); again != got {
			t.Errorf("%s: second pass changed %q to %q", tt.loc.Tag, got, again)
		}
	}
}

func TestZeroOptionsChangeNothing(t *testing.T) {
	f, err := NewVoiceFormatter(VoiceFormatterOptions{})
	if err != nil {
		t.Fatal(err)
	}
	in := "Call 9876543210 about $5 and 50% on 12/03/2026."
	if got := f.Filter(in); got != in {
		t.Fatalf("got %q", got)
	}
}

func TestChainCarriesSplitCurrencyPrefix(t *testing.T) {
	f, err := NewVoiceFormatter(DefaultVoiceFormatterOptions(EnIN))
	if err != nil {
		t.Fatal(err)
	}
	steps := []tcase{
		{"That costs Rs.", "That costs "},
		{"2.5 lakh.", "two point five lakh rupees."},
		{"Rs.", ""},
		{"500 is due.", "five hundred rupees is due."},
		{"Pay 500 Rs.", "Pay five hundred rupees."},
		{"Next.", "Next."},
	}
	for _, s := range steps {
		if got := f.Filter(s.in); got != s.want {
			t.Fatalf("Filter(%q) = %q, want %q", s.in, got, s.want)
		}
	}
	f.Filter("Costs Rs.")
	f.Reset()
	if got := f.Filter("5 apples."); got != "5 apples." {
		t.Fatalf("held text survived Reset: %q", got)
	}
}

func TestLocaleFor(t *testing.T) {
	for tag, want := range map[string]*Locale{"en": EnUS, "en-US": EnUS, "en_IN": EnIN, "hi-IN": HiIN, "HI": HiIN} {
		if got, ok := LocaleFor(tag); !ok || got != want {
			t.Errorf("LocaleFor(%q) = %v, %v", tag, got, ok)
		}
	}
	if _, ok := LocaleFor("fr-FR"); ok {
		t.Error("unexpected locale for fr-FR")
	}
}

func TestReviewSentences(t *testing.T) {
	tests := []struct {
		loc     *Locale
		numbers bool
		in      string
		want    string
	}{
		{EnUS, false, "Your total is $1,234.56 today.", "Your total is one thousand, two hundred and thirty-four dollars and fifty-six cents today."},
		{EnUS, false, "That costs $5 or $5.5 or $0.99 or $1.005.", "That costs five dollars or five dollars and fifty cents or zero dollars and ninety-nine cents or one point zero zero five dollars."},
		{EnUS, false, "We raised $5 million and $2.5M and $3k.", "We raised five million dollars and two point five million dollars and three thousand dollars."},
		{EnUS, false, "The price dropped by -5% to 12.50% and 0.5%.", "The price dropped by minus five percent to twelve point five percent and zero point five percent."},
		{EnUS, false, "Between 10-12 people at 10:30 AM, or 10:05 PM.", "Between 10-12 people at ten thirty A M, or ten oh five P M."},
		{EnUS, false, "The temperature is -5 degrees.", "The temperature is -5 degrees."},
		{EnUS, false, "In 2024 and 1999 and 2005 and 1905.", "In 2024 and 1999 and 2005 and 1905."},
		{EnUS, false, "Version v2.5.1 and iOS 17.4.1 released.", "Version v2.5.1 and iOS 17.4.1 released."},
		{EnUS, false, "Server IP is 192.168.1.1 port 8080.", "Server I P is 192.168.1.1 port 8080."},
		{EnUS, false, "Visit https://example.com/path?id=42&x=5km now.", "Visit https://example.com/path?id=42&x=5km now."},
		{EnUS, false, "Call +1 (415) 555-0100 or 415-555-0100 before 5 PM.", "Call 1 4 1 5 5 5 5 0 1 0 0 or 4 1 5 5 5 5 0 1 0 0 before five P M."},
		{EnUS, false, "Call 4155550100 and pay 500.", "Call 4 1 5 5 5 5 0 1 0 0 and pay 500."},
		{EnUS, false, "You have 3 items, the 1st and 22nd, about 3/4 full.", "You have 3 items, the 1st and 22nd, about 3/4 full."},
		{EnUS, false, "Order number 1234567890123456 shipped.", "Order number 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 shipped."},
		{EnUS, false, "Your OTP is 004216. It expires in 10 minutes.", "Your O T P is 0 0 4 2 1 6. It expires in 10 minutes."},
		{EnUS, false, "Use promo code SAVE20 for 20% off.", "Use promo code S A V E 2 0 for twenty percent off."},
		{EnUS, false, "The code is valid for 30 days.", "The code is valid for 30 days."},
		{EnUS, false, "Please enter the code. 2024 was a good year.", "Please enter the code. 2024 was a good year."},
		{EnUS, false, "Your PIN code 560001 is serviceable.", "Your P I N code 5 6 0 0 0 1 is serviceable."},
		{EnUS, false, "Email john.doe+test@example.co.in. Thanks.", "Email john dot doe plus test at example dot co dot in. Thanks."},
		{EnUS, false, "Flight AI 0420 leaves at 0900 hours, agent 007.", "Flight A I 0420 leaves at 0900 hours, agent 007."},
		{EnUS, false, "Plans at 250 500 1000 rupees.", "Plans at 250 500 1000 rupees."},
		{EnUS, false, "Card 4111 1111 1111 1111 expires 12/26.", "Card 4 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 expires 12/26."},
		{EnUS, false, "Ratio is 1,000.50 and 1,50,000 and 12,34,567.", "Ratio is 1,000.50 and 1,50,000 and 12,34,567."},
		{EnUS, false, "Tracking ID: AB-1234/XY 5678 arrives soon.", "Tracking I D: A B 1 2 3 4 X Y 5 6 7 8 arrives soon."},
		{EnUS, false, "Account number ending in 4321 has $2500000000.", "Account number ending in 4 3 2 1 has two billion, five hundred million dollars."},
		{EnUS, false, "Your reference number is 12345 dated 12/25/2024.", "Your reference number is 1 2 3 4 5 dated December 25th, twenty twenty-four."},
		{EnUS, false, "Booking code 2024-12-25 is confirmed.", "Booking code 2 0 2 4 1 2 2 5 is confirmed."},
		{EnUS, false, "A 3.5% fee, 2x speed, top 10, room 404, 24/7 support.", "A three point five percent fee, 2x speed, top 10, room 404, 24/7 support."},
		{EnUS, false, "Rs. 500 and Rs 1,50,000 and ₹2.5 lakh and 500 Rs and Rs.499/- only.", "five hundred rupees and one hundred and fifty thousand rupees and two point five lakh rupees and five hundred rupees and four hundred and ninety-nine rupees only."},
		{EnUS, false, "INR 2,00,000 or ₹10 cr or ₹5L or Re. 1 or ₹0.50.", "two hundred thousand rupees or ten crore rupees or five lakh rupees or one rupee or zero rupees and fifty paise."},
		{EnUS, false, "Others 5 and hours 10 and offers 3.", "Others 5 and hours 10 and offers 3."},
		{EnUS, false, "Call 9876543210 or +91 98765 43210 or 080-2345 6789 or 1800 123 4567.", "Call 9 8 7 6 5 4 3 2 1 0 or +91 98765 43210 or 080-2345 6789 or 1 8 0 0 1 2 3 4 5 6 7."},
		{EnUS, false, "Date 25/12/2024 and 25.12.2024 and 01-02-2024.", "Date 25/12/2024 and 25.12.2024 and January 2nd, twenty twenty-four."},
		{EnUS, false, "आपका बकाया ₹1,50,000 है और OTP 123456 है।", "आपका बकाया one hundred and fifty thousand rupees है और O T P 1 2 3 4 5 6 है।"},
		{EnUS, false, "कुल राशि रु. 2.5 लाख है, 15% छूट, 25/12/2024 तक।", "कुल राशि two point five lakh rupees है, fifteen percent छूट, 25/12/2024 तक।"},
		{EnUS, false, "आपका order 3 दिन में आएगा, total Rs. 499 है, call करें 9876543210 पर।", "आपका order 3 दिन में आएगा, total four hundred and ninety-nine rupees है, call करें 9 8 7 6 5 4 3 2 1 0 पर।"},
		{EnUS, false, "कोड 4821 दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।", "कोड 4821 दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।"},
		{EnUS, false, "Salary between 80000 90000 rupees, range ₹10-12 lakh.", "Salary between 80000 90000 rupees, range ten to twelve lakh rupees."},
		{EnUS, false, "Aadhaar 9123 4567 8901 and PAN number ABCDE1234F.", "Aadhaar 9 1 2 3 4 5 6 7 8 9 0 1 and P A N number A B C D E 1 2 3 4 F."},
		{EnUS, true, "Your total is $1,234.56 today.", "Your total is one thousand, two hundred and thirty-four dollars and fifty-six cents today."},
		{EnUS, true, "That costs $5 or $5.5 or $0.99 or $1.005.", "That costs five dollars or five dollars and fifty cents or zero dollars and ninety-nine cents or one point zero zero five dollars."},
		{EnUS, true, "We raised $5 million and $2.5M and $3k.", "We raised five million dollars and two point five million dollars and three thousand dollars."},
		{EnUS, true, "The price dropped by -5% to 12.50% and 0.5%.", "The price dropped by minus five percent to twelve point five percent and zero point five percent."},
		{EnUS, true, "The temperature is -5 degrees.", "The temperature is minus five degrees."},
		{EnUS, true, "Version v2.5.1 and iOS 17.4.1 released.", "Version v2.5.1 and iOS 17.4.1 released."},
		{EnUS, true, "Server IP is 192.168.1.1 port 8080.", "Server I P is 192.168.1.1 port eight thousand and eighty."},
		{EnUS, true, "Visit https://example.com/path?id=42&x=5km now.", "Visit https://example.com/path?id=42&x=5km now."},
		{EnUS, true, "Call +1 (415) 555-0100 or 415-555-0100 before 5 PM.", "Call 1 4 1 5 5 5 5 0 1 0 0 or 4 1 5 5 5 5 0 1 0 0 before five P M."},
		{EnUS, true, "Call 4155550100 and pay 500.", "Call 4 1 5 5 5 5 0 1 0 0 and pay five hundred."},
		{EnUS, true, "You have 3 items, the 1st and 22nd, about 3/4 full.", "You have three items, the 1st and 22nd, about 3/4 full."},
		{EnUS, true, "Order number 1234567890123456 shipped.", "Order number 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 shipped."},
		{EnUS, true, "Your OTP is 004216. It expires in 10 minutes.", "Your O T P is 0 0 4 2 1 6. It expires in ten minutes."},
		{EnUS, true, "Use promo code SAVE20 for 20% off.", "Use promo code S A V E 2 0 for twenty percent off."},
		{EnUS, true, "The code is valid for 30 days.", "The code is valid for thirty days."},
		{EnUS, true, "Your PIN code 560001 is serviceable.", "Your P I N code 5 6 0 0 0 1 is serviceable."},
		{EnUS, true, "Email john.doe+test@example.co.in. Thanks.", "Email john dot doe plus test at example dot co dot in. Thanks."},
		{EnUS, true, "Flight AI 0420 leaves at 0900 hours, agent 007.", "Flight A I 0 4 2 0 leaves at 0 9 0 0 hours, agent 0 0 7."},
		{EnUS, true, "Plans at 250 500 1000 rupees.", "Plans at two hundred and fifty five hundred one thousand rupees."},
		{EnUS, true, "Card 4111 1111 1111 1111 expires 12/26.", "Card 4 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 expires 12/26."},
		{EnUS, true, "Tracking ID: AB-1234/XY 5678 arrives soon.", "Tracking I D: A B 1 2 3 4 X Y 5 6 7 8 arrives soon."},
		{EnUS, true, "Account number ending in 4321 has $2500000000.", "Account number ending in 4 3 2 1 has two billion, five hundred million dollars."},
		{EnUS, true, "Your reference number is 12345 dated 12/25/2024.", "Your reference number is 1 2 3 4 5 dated December 25th, twenty twenty-four."},
		{EnUS, true, "Booking code 2024-12-25 is confirmed.", "Booking code 2 0 2 4 1 2 2 5 is confirmed."},
		{EnUS, true, "A 3.5% fee, 2x speed, top 10, room 404, 24/7 support.", "A three point five percent fee, 2x speed, top ten, room four hundred and four, 24/7 support."},
		{EnUS, true, "Rs. 500 and Rs 1,50,000 and ₹2.5 lakh and 500 Rs and Rs.499/- only.", "five hundred rupees and one hundred and fifty thousand rupees and two point five lakh rupees and five hundred rupees and four hundred and ninety-nine rupees only."},
		{EnUS, true, "INR 2,00,000 or ₹10 cr or ₹5L or Re. 1 or ₹0.50.", "two hundred thousand rupees or ten crore rupees or five lakh rupees or one rupee or zero rupees and fifty paise."},
		{EnUS, true, "Others 5 and hours 10 and offers 3.", "Others five and hours ten and offers three."},
		{EnUS, true, "Date 25/12/2024 and 25.12.2024 and 01-02-2024.", "Date 25/12/2024 and 25.12.2024 and January 2nd, twenty twenty-four."},
		{EnUS, true, "आपका बकाया ₹1,50,000 है और OTP 123456 है।", "आपका बकाया one hundred and fifty thousand rupees है और O T P 1 2 3 4 5 6 है।"},
		{EnUS, true, "कुल राशि रु. 2.5 लाख है, 15% छूट, 25/12/2024 तक।", "कुल राशि two point five lakh rupees है, fifteen percent छूट, 25/12/2024 तक।"},
		{EnUS, true, "आपका order 3 दिन में आएगा, total Rs. 499 है, call करें 9876543210 पर।", "आपका order three दिन में आएगा, total four hundred and ninety-nine rupees है, call करें 9 8 7 6 5 4 3 2 1 0 पर।"},
		{EnUS, true, "कोड 4821 दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।", "कोड four thousand, eight hundred and twenty-one दर्ज करें। twenty-one और ninety-nine और one hundred और one thousand and one और seventy-nine और eighty-nine।"},
		{EnUS, true, "Salary between 80000 90000 rupees, range ₹10-12 lakh.", "Salary between eighty thousand ninety thousand rupees, range ten to twelve lakh rupees."},
		{EnUS, true, "Aadhaar 9123 4567 8901 and PAN number ABCDE1234F.", "Aadhaar 9 1 2 3 4 5 6 7 8 9 0 1 and P A N number A B C D E 1 2 3 4 F."},
		{EnIN, false, "Your total is $1,234.56 today.", "Your total is one thousand two hundred and thirty-four dollars and fifty-six cents today."},
		{EnIN, false, "That costs $5 or $5.5 or $0.99 or $1.005.", "That costs five dollars or five dollars and fifty cents or zero dollars and ninety-nine cents or one point zero zero five dollars."},
		{EnIN, false, "We raised $5 million and $2.5M and $3k.", "We raised five million dollars and two point five million dollars and three thousand dollars."},
		{EnIN, false, "The price dropped by -5% to 12.50% and 0.5%.", "The price dropped by minus five percent to twelve point five percent and zero point five percent."},
		{EnIN, false, "Between 10-12 people at 10:30 AM, or 10:05 PM.", "Between 10-12 people at ten thirty A M, or ten oh five P M."},
		{EnIN, false, "The temperature is -5 degrees.", "The temperature is -5 degrees."},
		{EnIN, false, "In 2024 and 1999 and 2005 and 1905.", "In 2024 and 1999 and 2005 and 1905."},
		{EnIN, false, "Version v2.5.1 and iOS 17.4.1 released.", "Version v2.5.1 and iOS 17.4.1 released."},
		{EnIN, false, "Server IP is 192.168.1.1 port 8080.", "Server I P is 192.168.1.1 port 8080."},
		{EnIN, false, "Visit https://example.com/path?id=42&x=5km now.", "Visit https://example.com/path?id=42&x=5km now."},
		{EnIN, false, "Call +1 (415) 555-0100 or 415-555-0100 before 5 PM.", "Call 1 4 1 5 5 5 5 0 1 0 0 or 4 1 5 5 5 5 0 1 0 0 before five P M."},
		{EnIN, false, "Call 4155550100 and pay 500.", "Call 4 1 5 5 5 5 0 1 0 0 and pay 500."},
		{EnIN, false, "You have 3 items, the 1st and 22nd, about 3/4 full.", "You have 3 items, the 1st and 22nd, about 3/4 full."},
		{EnIN, false, "Order number 1234567890123456 shipped.", "Order number 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 shipped."},
		{EnIN, false, "Your OTP is 004216. It expires in 10 minutes.", "Your O T P is 0 0 4 2 1 6. It expires in 10 minutes."},
		{EnIN, false, "Use promo code SAVE20 for 20% off.", "Use promo code S A V E 2 0 for twenty percent off."},
		{EnIN, false, "The code is valid for 30 days.", "The code is valid for 30 days."},
		{EnIN, false, "Please enter the code. 2024 was a good year.", "Please enter the code. 2024 was a good year."},
		{EnIN, false, "Your PIN code 560001 is serviceable.", "Your P I N code 5 6 0 0 0 1 is serviceable."},
		{EnIN, false, "Email john.doe+test@example.co.in. Thanks.", "Email john dot doe plus test at example dot co dot in. Thanks."},
		{EnIN, false, "Flight AI 0420 leaves at 0900 hours, agent 007.", "Flight A I 0420 leaves at 0900 hours, agent 007."},
		{EnIN, false, "Plans at 250 500 1000 rupees.", "Plans at 250 500 1000 rupees."},
		{EnIN, false, "Card 4111 1111 1111 1111 expires 12/26.", "Card 4 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 expires 12/26."},
		{EnIN, false, "Ratio is 1,000.50 and 1,50,000 and 12,34,567.", "Ratio is 1,000.50 and 1,50,000 and 12,34,567."},
		{EnIN, false, "Tracking ID: AB-1234/XY 5678 arrives soon.", "Tracking I D: A B 1 2 3 4 X Y 5 6 7 8 arrives soon."},
		{EnIN, false, "Account number ending in 4321 has $2500000000.", "Account number ending in 4 3 2 1 has two hundred and fifty crore dollars."},
		{EnIN, false, "Your reference number is 12345 dated 12/25/2024.", "Your reference number is 1 2 3 4 5 dated 12/25/2024."},
		{EnIN, false, "Booking code 2024-12-25 is confirmed.", "Booking code 2 0 2 4 1 2 2 5 is confirmed."},
		{EnIN, false, "A 3.5% fee, 2x speed, top 10, room 404, 24/7 support.", "A three point five percent fee, 2x speed, top 10, room 404, 24/7 support."},
		{EnIN, false, "Rs. 500 and Rs 1,50,000 and ₹2.5 lakh and 500 Rs and Rs.499/- only.", "five hundred rupees and one lakh fifty thousand rupees and two point five lakh rupees and five hundred rupees and four hundred and ninety-nine rupees only."},
		{EnIN, false, "INR 2,00,000 or ₹10 cr or ₹5L or Re. 1 or ₹0.50.", "two lakh rupees or ten crore rupees or five lakh rupees or one rupee or zero rupees and fifty paise."},
		{EnIN, false, "Others 5 and hours 10 and offers 3.", "Others 5 and hours 10 and offers 3."},
		{EnIN, false, "Call 9876543210 or +91 98765 43210 or 080-2345 6789 or 1800 123 4567.", "Call 9 8 7 6 5 4 3 2 1 0 or 9 1 9 8 7 6 5 4 3 2 1 0 or 0 8 0 2 3 4 5 6 7 8 9 or 1 8 0 0 1 2 3 4 5 6 7."},
		{EnIN, false, "Date 25/12/2024 and 25.12.2024 and 01-02-2024.", "Date 25th December twenty twenty-four and 25th December twenty twenty-four and 1st February twenty twenty-four."},
		{EnIN, false, "आपका बकाया ₹1,50,000 है और OTP 123456 है।", "आपका बकाया one lakh fifty thousand rupees है और O T P 1 2 3 4 5 6 है।"},
		{EnIN, false, "कुल राशि रु. 2.5 लाख है, 15% छूट, 25/12/2024 तक।", "कुल राशि two point five lakh rupees है, fifteen percent छूट, 25th December twenty twenty-four तक।"},
		{EnIN, false, "आपका order 3 दिन में आएगा, total Rs. 499 है, call करें 9876543210 पर।", "आपका order 3 दिन में आएगा, total four hundred and ninety-nine rupees है, call करें 9 8 7 6 5 4 3 2 1 0 पर।"},
		{EnIN, false, "कोड 4821 दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।", "कोड 4821 दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।"},
		{EnIN, false, "Salary between 80000 90000 rupees, range ₹10-12 lakh.", "Salary between 80000 90000 rupees, range ten to twelve lakh rupees."},
		{EnIN, false, "Aadhaar 9123 4567 8901 and PAN number ABCDE1234F.", "Aadhaar 9 1 2 3 4 5 6 7 8 9 0 1 and P A N number A B C D E 1 2 3 4 F."},
		{EnIN, true, "Your total is $1,234.56 today.", "Your total is one thousand two hundred and thirty-four dollars and fifty-six cents today."},
		{EnIN, true, "That costs $5 or $5.5 or $0.99 or $1.005.", "That costs five dollars or five dollars and fifty cents or zero dollars and ninety-nine cents or one point zero zero five dollars."},
		{EnIN, true, "We raised $5 million and $2.5M and $3k.", "We raised five million dollars and two point five million dollars and three thousand dollars."},
		{EnIN, true, "The price dropped by -5% to 12.50% and 0.5%.", "The price dropped by minus five percent to twelve point five percent and zero point five percent."},
		{EnIN, true, "The temperature is -5 degrees.", "The temperature is minus five degrees."},
		{EnIN, true, "Version v2.5.1 and iOS 17.4.1 released.", "Version v2.5.1 and iOS 17.4.1 released."},
		{EnIN, true, "Server IP is 192.168.1.1 port 8080.", "Server I P is 192.168.1.1 port eight thousand and eighty."},
		{EnIN, true, "Visit https://example.com/path?id=42&x=5km now.", "Visit https://example.com/path?id=42&x=5km now."},
		{EnIN, true, "Call +1 (415) 555-0100 or 415-555-0100 before 5 PM.", "Call 1 4 1 5 5 5 5 0 1 0 0 or 4 1 5 5 5 5 0 1 0 0 before five P M."},
		{EnIN, true, "Call 4155550100 and pay 500.", "Call 4 1 5 5 5 5 0 1 0 0 and pay five hundred."},
		{EnIN, true, "You have 3 items, the 1st and 22nd, about 3/4 full.", "You have three items, the 1st and 22nd, about 3/4 full."},
		{EnIN, true, "Order number 1234567890123456 shipped.", "Order number 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 shipped."},
		{EnIN, true, "Your OTP is 004216. It expires in 10 minutes.", "Your O T P is 0 0 4 2 1 6. It expires in ten minutes."},
		{EnIN, true, "Use promo code SAVE20 for 20% off.", "Use promo code S A V E 2 0 for twenty percent off."},
		{EnIN, true, "The code is valid for 30 days.", "The code is valid for thirty days."},
		{EnIN, true, "Your PIN code 560001 is serviceable.", "Your P I N code 5 6 0 0 0 1 is serviceable."},
		{EnIN, true, "Email john.doe+test@example.co.in. Thanks.", "Email john dot doe plus test at example dot co dot in. Thanks."},
		{EnIN, true, "Flight AI 0420 leaves at 0900 hours, agent 007.", "Flight A I 0 4 2 0 leaves at 0 9 0 0 hours, agent 0 0 7."},
		{EnIN, true, "Plans at 250 500 1000 rupees.", "Plans at two hundred and fifty five hundred one thousand rupees."},
		{EnIN, true, "Card 4111 1111 1111 1111 expires 12/26.", "Card 4 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 expires 12/26."},
		{EnIN, true, "Tracking ID: AB-1234/XY 5678 arrives soon.", "Tracking I D: A B 1 2 3 4 X Y 5 6 7 8 arrives soon."},
		{EnIN, true, "Account number ending in 4321 has $2500000000.", "Account number ending in 4 3 2 1 has two hundred and fifty crore dollars."},
		{EnIN, true, "Your reference number is 12345 dated 12/25/2024.", "Your reference number is 1 2 3 4 5 dated 12/25/2024."},
		{EnIN, true, "Booking code 2024-12-25 is confirmed.", "Booking code 2 0 2 4 1 2 2 5 is confirmed."},
		{EnIN, true, "A 3.5% fee, 2x speed, top 10, room 404, 24/7 support.", "A three point five percent fee, 2x speed, top ten, room four hundred and four, 24/7 support."},
		{EnIN, true, "Rs. 500 and Rs 1,50,000 and ₹2.5 lakh and 500 Rs and Rs.499/- only.", "five hundred rupees and one lakh fifty thousand rupees and two point five lakh rupees and five hundred rupees and four hundred and ninety-nine rupees only."},
		{EnIN, true, "INR 2,00,000 or ₹10 cr or ₹5L or Re. 1 or ₹0.50.", "two lakh rupees or ten crore rupees or five lakh rupees or one rupee or zero rupees and fifty paise."},
		{EnIN, true, "Others 5 and hours 10 and offers 3.", "Others five and hours ten and offers three."},
		{EnIN, true, "Date 25/12/2024 and 25.12.2024 and 01-02-2024.", "Date 25th December twenty twenty-four and 25th December twenty twenty-four and 1st February twenty twenty-four."},
		{EnIN, true, "आपका बकाया ₹1,50,000 है और OTP 123456 है।", "आपका बकाया one lakh fifty thousand rupees है और O T P 1 2 3 4 5 6 है।"},
		{EnIN, true, "कुल राशि रु. 2.5 लाख है, 15% छूट, 25/12/2024 तक।", "कुल राशि two point five lakh rupees है, fifteen percent छूट, 25th December twenty twenty-four तक।"},
		{EnIN, true, "आपका order 3 दिन में आएगा, total Rs. 499 है, call करें 9876543210 पर।", "आपका order three दिन में आएगा, total four hundred and ninety-nine rupees है, call करें 9 8 7 6 5 4 3 2 1 0 पर।"},
		{EnIN, true, "कोड 4821 दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।", "कोड four thousand eight hundred and twenty-one दर्ज करें। twenty-one और ninety-nine और one hundred और one thousand and one और seventy-nine और eighty-nine।"},
		{EnIN, true, "Salary between 80000 90000 rupees, range ₹10-12 lakh.", "Salary between eighty thousand ninety thousand rupees, range ten to twelve lakh rupees."},
		{EnIN, true, "Aadhaar 9123 4567 8901 and PAN number ABCDE1234F.", "Aadhaar 9 1 2 3 4 5 6 7 8 9 0 1 and P A N number A B C D E 1 2 3 4 F."},
		{HiIN, false, "Your total is $1,234.56 today.", "Your total is एक हज़ार दो सौ चौंतीस डॉलर और छप्पन सेंट today."},
		{HiIN, false, "That costs $5 or $5.5 or $0.99 or $1.005.", "That costs पाँच डॉलर or पाँच डॉलर और पचास सेंट or निन्यानवे सेंट or एक दशमलव शून्य शून्य पाँच डॉलर."},
		{HiIN, false, "We raised $5 million and $2.5M and $3k.", "We raised पाँच मिलियन डॉलर and दो दशमलव पाँच मिलियन डॉलर and तीन हज़ार डॉलर."},
		{HiIN, false, "The price dropped by -5% to 12.50% and 0.5%.", "The price dropped by माइनस पाँच प्रतिशत to बारह दशमलव पाँच प्रतिशत and शून्य दशमलव पाँच प्रतिशत."},
		{HiIN, false, "Between 10-12 people at 10:30 AM, or 10:05 PM.", "Between 10-12 people at सुबह साढ़े दस बजे, or रात दस बजकर पाँच मिनट."},
		{HiIN, false, "The temperature is -5 degrees.", "The temperature is -5 degrees."},
		{HiIN, false, "In 2024 and 1999 and 2005 and 1905.", "In 2024 and 1999 and 2005 and 1905."},
		{HiIN, false, "Version v2.5.1 and iOS 17.4.1 released.", "Version v2.5.1 and iOS 17.4.1 released."},
		{HiIN, false, "Server IP is 192.168.1.1 port 8080.", "Server I P is 192.168.1.1 port 8080."},
		{HiIN, false, "Visit https://example.com/path?id=42&x=5km now.", "Visit https://example.com/path?id=42&x=5km now."},
		{HiIN, false, "Call +1 (415) 555-0100 or 415-555-0100 before 5 PM.", "Call एक चार एक पाँच पाँच पाँच पाँच शून्य एक शून्य शून्य or चार एक पाँच पाँच पाँच पाँच शून्य एक शून्य शून्य before शाम पाँच बजे."},
		{HiIN, false, "Call 4155550100 and pay 500.", "Call चार एक पाँच पाँच पाँच पाँच शून्य एक शून्य शून्य and pay 500."},
		{HiIN, false, "You have 3 items, the 1st and 22nd, about 3/4 full.", "You have 3 items, the 1st and 22nd, about 3/4 full."},
		{HiIN, false, "Order number 1234567890123456 shipped.", "Order number एक दो तीन चार पाँच छह सात आठ नौ शून्य एक दो तीन चार पाँच छह shipped."},
		{HiIN, false, "Your OTP is 004216. It expires in 10 minutes.", "Your O T P is शून्य शून्य चार दो एक छह. It expires in 10 minutes."},
		{HiIN, false, "Use promo code SAVE20 for 20% off.", "Use promo code S A V E दो शून्य for बीस प्रतिशत off."},
		{HiIN, false, "The code is valid for 30 days.", "The code is valid for 30 days."},
		{HiIN, false, "Please enter the code. 2024 was a good year.", "Please enter the code. 2024 was a good year."},
		{HiIN, false, "Your PIN code 560001 is serviceable.", "Your P I N code पाँच छह शून्य शून्य शून्य एक is serviceable."},
		{HiIN, false, "Email john.doe+test@example.co.in. Thanks.", "Email john dot doe plus test at example dot co dot in. Thanks."},
		{HiIN, false, "Flight AI 0420 leaves at 0900 hours, agent 007.", "Flight A I 0420 leaves at 0900 hours, agent 007."},
		{HiIN, false, "Plans at 250 500 1000 rupees.", "Plans at 250 500 1000 rupees."},
		{HiIN, false, "Card 4111 1111 1111 1111 expires 12/26.", "Card चार एक एक एक एक एक एक एक एक एक एक एक एक एक एक एक expires 12/26."},
		{HiIN, false, "Ratio is 1,000.50 and 1,50,000 and 12,34,567.", "Ratio is 1,000.50 and 1,50,000 and 12,34,567."},
		{HiIN, false, "Tracking ID: AB-1234/XY 5678 arrives soon.", "Tracking I D: A B एक दो तीन चार X Y पाँच छह सात आठ arrives soon."},
		{HiIN, false, "Account number ending in 4321 has $2500000000.", "Account number ending in चार तीन दो एक has दो सौ पचास करोड़ डॉलर."},
		{HiIN, false, "Your reference number is 12345 dated 12/25/2024.", "Your reference number is एक दो तीन चार पाँच dated 12/25/2024."},
		{HiIN, false, "Booking code 2024-12-25 is confirmed.", "Booking code दो शून्य दो चार एक दो दो पाँच is confirmed."},
		{HiIN, false, "A 3.5% fee, 2x speed, top 10, room 404, 24/7 support.", "A तीन दशमलव पाँच प्रतिशत fee, 2x speed, top 10, room 404, 24/7 support."},
		{HiIN, false, "Rs. 500 and Rs 1,50,000 and ₹2.5 lakh and 500 Rs and Rs.499/- only.", "पाँच सौ रुपये and एक लाख पचास हज़ार रुपये and दो दशमलव पाँच लाख रुपये and पाँच सौ रुपये and चार सौ निन्यानवे रुपये only."},
		{HiIN, false, "INR 2,00,000 or ₹10 cr or ₹5L or Re. 1 or ₹0.50.", "दो लाख रुपये or दस करोड़ रुपये or पाँच लाख रुपये or एक रुपया or पचास पैसे."},
		{HiIN, false, "Others 5 and hours 10 and offers 3.", "Others 5 and hours 10 and offers 3."},
		{HiIN, false, "Call 9876543210 or +91 98765 43210 or 080-2345 6789 or 1800 123 4567.", "Call नौ आठ सात छह पाँच चार तीन दो एक शून्य or नौ एक नौ आठ सात छह पाँच चार तीन दो एक शून्य or शून्य आठ शून्य दो तीन चार पाँच छह सात आठ नौ or एक आठ शून्य शून्य एक दो तीन चार पाँच छह सात."},
		{HiIN, false, "Date 25/12/2024 and 25.12.2024 and 01-02-2024.", "Date पच्चीस दिसंबर दो हज़ार चौबीस and पच्चीस दिसंबर दो हज़ार चौबीस and एक फ़रवरी दो हज़ार चौबीस."},
		{HiIN, false, "आपका बकाया ₹1,50,000 है और OTP 123456 है।", "आपका बकाया एक लाख पचास हज़ार रुपये है और O T P एक दो तीन चार पाँच छह है।"},
		{HiIN, false, "कुल राशि रु. 2.5 लाख है, 15% छूट, 25/12/2024 तक।", "कुल राशि दो दशमलव पाँच लाख रुपये है, पंद्रह प्रतिशत छूट, पच्चीस दिसंबर दो हज़ार चौबीस तक।"},
		{HiIN, false, "आपका order 3 दिन में आएगा, total Rs. 499 है, call करें 9876543210 पर।", "आपका order 3 दिन में आएगा, total चार सौ निन्यानवे रुपये है, call करें नौ आठ सात छह पाँच चार तीन दो एक शून्य पर।"},
		{HiIN, false, "कोड 4821 दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।", "कोड चार आठ दो एक दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।"},
		{HiIN, false, "Salary between 80000 90000 rupees, range ₹10-12 lakh.", "Salary between 80000 90000 rupees, range दस से बारह लाख रुपये."},
		{HiIN, false, "Aadhaar 9123 4567 8901 and PAN number ABCDE1234F.", "Aadhaar नौ एक दो तीन चार पाँच छह सात आठ नौ शून्य एक and P A N number A B C D E एक दो तीन चार F."},
		{HiIN, true, "Your total is $1,234.56 today.", "Your total is एक हज़ार दो सौ चौंतीस डॉलर और छप्पन सेंट today."},
		{HiIN, true, "That costs $5 or $5.5 or $0.99 or $1.005.", "That costs पाँच डॉलर or पाँच डॉलर और पचास सेंट or निन्यानवे सेंट or एक दशमलव शून्य शून्य पाँच डॉलर."},
		{HiIN, true, "We raised $5 million and $2.5M and $3k.", "We raised पाँच मिलियन डॉलर and दो दशमलव पाँच मिलियन डॉलर and तीन हज़ार डॉलर."},
		{HiIN, true, "The price dropped by -5% to 12.50% and 0.5%.", "The price dropped by माइनस पाँच प्रतिशत to बारह दशमलव पाँच प्रतिशत and शून्य दशमलव पाँच प्रतिशत."},
		{HiIN, true, "The temperature is -5 degrees.", "The temperature is माइनस पाँच degrees."},
		{HiIN, true, "Version v2.5.1 and iOS 17.4.1 released.", "Version v2.5.1 and iOS 17.4.1 released."},
		{HiIN, true, "Server IP is 192.168.1.1 port 8080.", "Server I P is 192.168.1.1 port आठ हज़ार अस्सी."},
		{HiIN, true, "Visit https://example.com/path?id=42&x=5km now.", "Visit https://example.com/path?id=42&x=5km now."},
		{HiIN, true, "Call +1 (415) 555-0100 or 415-555-0100 before 5 PM.", "Call एक चार एक पाँच पाँच पाँच पाँच शून्य एक शून्य शून्य or चार एक पाँच पाँच पाँच पाँच शून्य एक शून्य शून्य before शाम पाँच बजे."},
		{HiIN, true, "Call 4155550100 and pay 500.", "Call चार एक पाँच पाँच पाँच पाँच शून्य एक शून्य शून्य and pay पाँच सौ."},
		{HiIN, true, "You have 3 items, the 1st and 22nd, about 3/4 full.", "You have तीन items, the 1st and 22nd, about 3/4 full."},
		{HiIN, true, "Order number 1234567890123456 shipped.", "Order number एक दो तीन चार पाँच छह सात आठ नौ शून्य एक दो तीन चार पाँच छह shipped."},
		{HiIN, true, "Your OTP is 004216. It expires in 10 minutes.", "Your O T P is शून्य शून्य चार दो एक छह. It expires in दस minutes."},
		{HiIN, true, "Use promo code SAVE20 for 20% off.", "Use promo code S A V E दो शून्य for बीस प्रतिशत off."},
		{HiIN, true, "The code is valid for 30 days.", "The code is valid for तीस days."},
		{HiIN, true, "Your PIN code 560001 is serviceable.", "Your P I N code पाँच छह शून्य शून्य शून्य एक is serviceable."},
		{HiIN, true, "Email john.doe+test@example.co.in. Thanks.", "Email john dot doe plus test at example dot co dot in. Thanks."},
		{HiIN, true, "Flight AI 0420 leaves at 0900 hours, agent 007.", "Flight A I शून्य चार दो शून्य leaves at शून्य नौ शून्य शून्य hours, agent शून्य शून्य सात."},
		{HiIN, true, "Plans at 250 500 1000 rupees.", "Plans at दो सौ पचास पाँच सौ एक हज़ार rupees."},
		{HiIN, true, "Card 4111 1111 1111 1111 expires 12/26.", "Card चार एक एक एक एक एक एक एक एक एक एक एक एक एक एक एक expires 12/26."},
		{HiIN, true, "Tracking ID: AB-1234/XY 5678 arrives soon.", "Tracking I D: A B एक दो तीन चार X Y पाँच छह सात आठ arrives soon."},
		{HiIN, true, "Account number ending in 4321 has $2500000000.", "Account number ending in चार तीन दो एक has दो सौ पचास करोड़ डॉलर."},
		{HiIN, true, "Your reference number is 12345 dated 12/25/2024.", "Your reference number is एक दो तीन चार पाँच dated 12/25/2024."},
		{HiIN, true, "Booking code 2024-12-25 is confirmed.", "Booking code दो शून्य दो चार एक दो दो पाँच is confirmed."},
		{HiIN, true, "A 3.5% fee, 2x speed, top 10, room 404, 24/7 support.", "A तीन दशमलव पाँच प्रतिशत fee, 2x speed, top दस, room चार सौ चार, 24/7 support."},
		{HiIN, true, "Rs. 500 and Rs 1,50,000 and ₹2.5 lakh and 500 Rs and Rs.499/- only.", "पाँच सौ रुपये and एक लाख पचास हज़ार रुपये and दो दशमलव पाँच लाख रुपये and पाँच सौ रुपये and चार सौ निन्यानवे रुपये only."},
		{HiIN, true, "INR 2,00,000 or ₹10 cr or ₹5L or Re. 1 or ₹0.50.", "दो लाख रुपये or दस करोड़ रुपये or पाँच लाख रुपये or एक रुपया or पचास पैसे."},
		{HiIN, true, "Others 5 and hours 10 and offers 3.", "Others पाँच and hours दस and offers तीन."},
		{HiIN, true, "Date 25/12/2024 and 25.12.2024 and 01-02-2024.", "Date पच्चीस दिसंबर दो हज़ार चौबीस and पच्चीस दिसंबर दो हज़ार चौबीस and एक फ़रवरी दो हज़ार चौबीस."},
		{HiIN, true, "आपका बकाया ₹1,50,000 है और OTP 123456 है।", "आपका बकाया एक लाख पचास हज़ार रुपये है और O T P एक दो तीन चार पाँच छह है।"},
		{HiIN, true, "कुल राशि रु. 2.5 लाख है, 15% छूट, 25/12/2024 तक।", "कुल राशि दो दशमलव पाँच लाख रुपये है, पंद्रह प्रतिशत छूट, पच्चीस दिसंबर दो हज़ार चौबीस तक।"},
		{HiIN, true, "आपका order 3 दिन में आएगा, total Rs. 499 है, call करें 9876543210 पर।", "आपका order तीन दिन में आएगा, total चार सौ निन्यानवे रुपये है, call करें नौ आठ सात छह पाँच चार तीन दो एक शून्य पर।"},
		{HiIN, true, "कोड 4821 दर्ज करें। 21 और 99 और 100 और 1001 और 79 और 89।", "कोड चार आठ दो एक दर्ज करें। इक्कीस और निन्यानवे और एक सौ और एक हज़ार एक और उनासी और नवासी।"},
		{HiIN, true, "Salary between 80000 90000 rupees, range ₹10-12 lakh.", "Salary between अस्सी हज़ार नब्बे हज़ार rupees, range दस से बारह लाख रुपये."},
		{HiIN, true, "Aadhaar 9123 4567 8901 and PAN number ABCDE1234F.", "Aadhaar नौ एक दो तीन चार पाँच छह सात आठ नौ शून्य एक and P A N number A B C D E एक दो तीन चार F."},
	}
	for _, tt := range tests {
		o := DefaultVoiceFormatterOptions(tt.loc)
		o.ExpandNumbers = tt.numbers
		f, err := NewVoiceFormatter(o)
		if err != nil {
			t.Fatal(err)
		}
		got := f.Transform(tt.in)
		if got != tt.want {
			t.Errorf("%s numbers=%v %q:\n got %q\nwant %q", tt.loc.Tag, tt.numbers, tt.in, got, tt.want)
		}
		if again := f.Transform(got); again != got {
			t.Errorf("%s numbers=%v: second pass changed %q to %q", tt.loc.Tag, tt.numbers, got, again)
		}
	}
}

func TestNormalizeTimes(t *testing.T) {
	run(t, "en-US", NormalizeTimes(EnUS), []tcase{
		{"at 10:30 AM", "at ten thirty A M"},
		{"at 10:05 p.m. Then", "at ten oh five P M. Then"},
		{"by 5 PM", "by five P M"},
		{"at 9:00 am", "at nine A M"},
		{"at 14:30", "at two thirty P M"},
		{"at 09:00", "at nine o'clock"},
		{"at 10:30:00", "at 10:30:00"},
		{"ratio 25:61", "ratio 25:61"},
		{"I am 5 amazing", "I am 5 amazing"},
		{"at 13 PM", "at 13 PM"},
	})
	run(t, "hi-IN", NormalizeTimes(HiIN), []tcase{
		{"10:30 बजे पर", "साढ़े दस बजे पर"}, {"सुबह 9:00 पर", "सुबह नौ बजे पर"}, {"16:10 का अनुपात", "16:10 का अनुपात"},
		{"शाम 6:00 तक", "शाम छह बजे तक"},
		{"9:10 बजे", "नौ बजकर दस मिनट"}, {"9:05 बजे", "नौ बजकर पाँच मिनट"},
		{"at 9:15 AM", "at सुबह सवा नौ बजे"}, {"at 9:45 PM", "at रात पौने दस बजे"}, {"at 12:45 PM", "at दोपहर पौने एक बजे"},
		{"at 1:30 PM", "at दोपहर डेढ़ बजे"}, {"at 14:30", "at दोपहर ढाई बजे"}, {"at 00:00", "at रात बारह बजे"},
		{"at 3:00 AM", "at रात तीन बजे"}, {"at 6:00 AM", "at सुबह छह बजे"}, {"at 12 PM", "at दोपहर बारह बजे"},
		{"at 19:20", "at शाम सात बजकर बीस मिनट"}, {"at 20:00", "at रात आठ बजे"}, {"रात 11:30 PM", "रात साढ़े ग्यारह बजे"},
		{"at 09:00", "at नौ बजे"}, {"at 9:30", "at साढ़े नौ बजे"},
	})
}

func TestChainFlushesHeldPrefixWithoutAmount(t *testing.T) {
	f, err := NewVoiceFormatter(DefaultVoiceFormatterOptions(EnIN))
	if err != nil {
		t.Fatal(err)
	}
	steps := []tcase{
		{"Prices in Rs.", "Prices in "},
		{"Thank you.", "rupees. Thank you."},
		{"Total Rs.", "Total "},
		{" 2.5 lakh.", "two point five lakh rupees."},
	}
	for _, s := range steps {
		if got := f.Filter(s.in); got != s.want {
			t.Fatalf("Filter(%q) = %q, want %q", s.in, got, s.want)
		}
	}
	a, b := f.Fork(), f.Fork()
	if got := a.Filter("Your total is Rs."); got != "Your total is " {
		t.Fatalf("fork a = %q", got)
	}
	if got := b.Filter("Hello there."); got != "Hello there." {
		t.Fatalf("fork b got held text of fork a: %q", got)
	}
	if got := a.Filter("500 only."); got != "five hundred rupees only." {
		t.Fatalf("fork a = %q", got)
	}
}

func TestFormatterLeavesURLsAlone(t *testing.T) {
	f, err := NewVoiceFormatter(DefaultVoiceFormatterOptions(EnUS))
	if err != nil {
		t.Fatal(err)
	}
	in := "See https://example.com/a?id=42&x=5km. Then pay $5."
	want := "See https://example.com/a?id=42&x=5km. Then pay five dollars."
	if got := f.Transform(in); got != want {
		t.Fatalf("got %q", got)
	}
}

func TestRoundTwoRegressions(t *testing.T) {
	tests := []struct {
		loc     *Locale
		numbers bool
		in      string
		want    string
	}{
		{EnIN, false, "Please pay ₹500 to 9876543210 on UPI.", "Please pay five hundred rupees to 9 8 7 6 5 4 3 2 1 0 on U P I."},
		{EnIN, false, "Send Rs. 2,000 to 3 vendors today.", "Send two thousand rupees to 3 vendors today."},
		{EnIN, false, "Refund ₹500 to 12 customers.", "Refund five hundred rupees to 12 customers."},
		{EnIN, false, "Price is ₹999 - 10% off today.", "Price is nine hundred and ninety-nine rupees - ten percent off today."},
		{EnIN, false, "Price is ₹999-10% off today.", "Price is nine hundred and ninety-nine rupees-ten percent off today."},
		{EnIN, false, "EMI ₹5,000 to 6,000 per month.", "E M I five thousand rupees to 6,000 per month."},
		{EnUS, false, "Send $20 to 5 friends", "Send twenty dollars to 5 friends"},
		{EnUS, false, "Transfer $50 to 2 accounts; price $100 - 20% discount.", "Transfer fifty dollars to 2 accounts; price one hundred dollars - twenty percent discount."},
		{HiIN, false, "Please pay ₹500 to 9876543210 on UPI.", "Please pay पाँच सौ रुपये to नौ आठ सात छह पाँच चार तीन दो एक शून्य on U P I."},
		{HiIN, false, "Send Rs. 2,000 to 3 vendors today.", "Send दो हज़ार रुपये to 3 vendors today."},
		{EnIN, false, "Budget ₹10-12 lakh.", "Budget ten to twelve lakh rupees."},
		{EnIN, false, "Budget ₹10–12 lakh.", "Budget ten to twelve lakh rupees."},
		{EnIN, false, "Budget ₹10 to ₹12 lakh.", "Budget ten to twelve lakh rupees."},
		{EnIN, false, "Budget ₹10 to 12 lakh.", "Budget ten to twelve lakh rupees."},
		{EnIN, false, "Budget ₹2-3k.", "Budget two to three thousand rupees."},
		{EnUS, false, "Pay $10-12 or $10 to $12.", "Pay ten to twelve dollars or ten to twelve dollars."},
		{EnUS, false, "Budget $5-10 million.", "Budget five to ten million dollars."},
		{HiIN, false, "₹10 से 12 लाख, ₹10-12 लाख", "दस रुपये से 12 लाख, दस से बारह लाख रुपये"},
		{HiIN, false, "कल 9:00 बजे या 10:30 बजे आइए।", "कल नौ बजे या साढ़े दस बजे आइए।"},
		{EnIN, false, "कल 9:00 बजे या 10:30 बजे आइए।", "कल nine बजे या ten thirty आइए।"},
		{EnUS, false, "Come at 9:00 o'clock.", "Come at nine o'clock."},
		{EnUS, false, "Open 09:00 to 18:00, midnight 00:00, from 12:00.", "Open nine o'clock to six P M, midnight twelve A M, from twelve o'clock."},
		{EnUS, false, "Lunch at 13:30.", "Lunch at one thirty P M."},
		{EnUS, false, "Score 21:19, aspect 16:10, John 3:16, ratio 4:30.", "Score 21:19, aspect 16:10, John 3:16, ratio 4:30."},
		{HiIN, false, "शाम 18:00 बजे", "शाम छह बजे"},
		{EnUS, false, "Refund of -$5 or $-5 or -₹500 or (₹500).", "Refund of minus five dollars or minus five dollars or minus five hundred rupees or (five hundred rupees)."},
		{HiIN, false, "Refund -$5", "Refund माइनस पाँच डॉलर"},
		{EnUS, true, "Seat 07 on 05 March, March 09, order 00123.", "Seat 0 7 on five March, March nine, order 0 0 1 2 3."},
		{HiIN, true, "05 March को", "पाँच March को"},
		{EnUS, false, "Ref. 12345 and Order No. 12345 and A/c. 000123456.", "Ref. 1 2 3 4 5 and Order No. 1 2 3 4 5 and A/c. 0 0 0 1 2 3 4 5 6."},
		{EnUS, false, "Please enter the code. 2024 was a good year.", "Please enter the code. 2024 was a good year."},
	}
	for _, tt := range tests {
		o := DefaultVoiceFormatterOptions(tt.loc)
		o.ExpandNumbers = tt.numbers
		f, err := NewVoiceFormatter(o)
		if err != nil {
			t.Fatal(err)
		}
		got := f.Transform(tt.in)
		if got != tt.want {
			t.Errorf("%s numbers=%v %q:\n got %q\nwant %q", tt.loc.Tag, tt.numbers, tt.in, got, tt.want)
		}
		if again := f.Transform(got); again != got {
			t.Errorf("%s numbers=%v: second pass changed %q to %q", tt.loc.Tag, tt.numbers, got, again)
		}
	}
}

func TestOuterChainKeepsFormatterHoldBack(t *testing.T) {
	formatter, err := NewVoiceFormatter(DefaultVoiceFormatterOptions(EnIN))
	if err != nil {
		t.Fatal(err)
	}
	pronounce, _ := Pronunciations(map[string]string{"Siobhan": "ʃəˈvɔːn"}, SSMLPhoneme)
	outer := NewChain(formatter, pronounce)
	if got := outer.Filter("Siobhan, that costs Rs."); got != `<phoneme alphabet="ipa" ph="ʃəˈvɔːn">Siobhan</phoneme>, that costs ` {
		t.Fatalf("first = %q", got)
	}
	if got := outer.Filter("2.5 lakh."); got != "two point five lakh rupees." {
		t.Fatalf("second = %q", got)
	}
	outer.Filter("Total Rs.")
	fork := outer.Fork()
	if got := fork.Filter("500 only."); got != "500 only." {
		t.Fatalf("fork inherited held text: %q", got)
	}
	outer.Reset()
	if got := outer.Filter("500 only."); got != "500 only." {
		t.Fatalf("held text survived Reset: %q", got)
	}
}

func TestPercentageRangesMinusAndZeros(t *testing.T) {
	run(t, "en-US", ExpandPercentages(EnUS), []tcase{
		{"a 5-10% rise", "a 5 to ten percent rise"},
		{"a 5–10% rise", "a 5 to ten percent rise"},
		{"2.5 - 3% fees", "2.5 to three percent fees"},
		{"5%-10%", "five percent to ten percent"},
		{"Q3-5%", "Q3-five percent"},
		{"+/-5%", "+/-five percent"},
		{"1-2-3%", "1-2-three percent"},
		{"2025-2026", "2025-2026"},
		{"5-10 km", "5-10 km"},
		{"5% -2%", "five percent minus two percent"},
		{"down -5% today", "down minus five percent today"},
		{"(−2.5%)", "(minus two point five percent)"},
		{"-5%", "minus five percent"},
		{"1.10%", "one point one percent"},
		{"1.0%", "one percent"},
		{"0.25%", "zero point two five percent"},
		{"a .5% fee", "a zero point five percent fee"},
		{"up .25 %", "up zero point two five percent"},
		{"-.5%", "minus zero point five percent"},
	})
	run(t, "en-US zeros", ExpandPercentagesReadingZeros(EnUS), []tcase{
		{"5.0-10.50%", "5.0 to ten point five zero percent"},
		{"-1.10%", "minus one point one zero percent"},
		{"1.10%", "one point one zero percent"},
		{"1.0%", "one point zero percent"},
		{"0.25%", "zero point two five percent"},
		{"50%", "fifty percent"},
		{".50%", "zero point five zero percent"},
	})
	run(t, "en-IN", ExpandPercentages(EnIN), []tcase{
		{"a 5-10% rise", "a 5 to ten percent rise"},
		{"down -5% today", "down minus five percent today"},
	})
	run(t, "hi-IN", ExpandPercentages(HiIN), []tcase{
		{"5-10% छूट", "5 से दस प्रतिशत छूट"},
		{"−2.5% गिरावट", "माइनस दो दशमलव पाँच प्रतिशत गिरावट"},
		{".5%", "शून्य दशमलव पाँच प्रतिशत"},
	})
}

func TestUnitRatesDegreesRangesAndMinus(t *testing.T) {
	run(t, "en-US", ExpandUnits(EnUS), []tcase{
		{"It is 25°C today", "It is 25 degrees Celsius today"},
		{"at 98.6°F", "at 98.6 degrees Fahrenheit"},
		{"72 °F", "72 degrees Fahrenheit"},
		{"1°C warmer", "1 degree Celsius warmer"},
		{"a 90° turn", "a 90 degrees turn"},
		{"1.0°C", "1.0 degrees Celsius"},
		{"72 ° F", "72 degrees Fahrenheit"},
		{"It is 25°c today", "It is 25 degrees Celsius today"},
		{"at 72°f", "at 72 degrees Fahrenheit"},
		{"72 °f", "72 degrees Fahrenheit"},
		{"1°c warmer", "1 degree Celsius warmer"},
		{"72 ° f", "72 degrees Fahrenheit"},
		{"40°N", "40°N"},
		{"25°celsius", "25°celsius"},
		{"40°30′N", "40°30′N"},

		{"a 5-10km run", "a 5 to 10 kilometers run"},
		{"a 5–10km run", "a 5 to 10 kilometers run"},
		{"20-25°C", "20 to 25 degrees Celsius"},
		{"20–25°C", "20 to 25 degrees Celsius"},
		{"2.5 - 3°C overnight", "2.5 to 3 degrees Celsius overnight"},
		{"5 - 10 km", "5 to 10 kilometers"},
		{"5km-10km", "5 kilometers to 10 kilometers"},
		{"5°C-10°C", "5 degrees Celsius to 10 degrees Celsius"},
		{"5-10 m/s", "5 to 10 meters per second"},

		{"Q3-5km", "Q3-5 kilometers"},
		{"1-2-3km", "1-2-3 kilometers"},
		{"2025-2026", "2025-2026"},
		{"5-10%", "5-10%"},
		{"5-10 people", "5-10 people"},
		{"5km -2km", "5 kilometers minus 2 kilometers"},
		{"accurate to +/-0.5°C", "accurate to +/-0.5 degrees Celsius"},
		{"+/-2km", "+/-2 kilometers"},
		{"5km/-3km", "5 kilometers/-3 kilometers"},

		{"-1°C", "minus 1 degree Celsius"},
		{"-5°C", "minus 5 degrees Celsius"},
		{"−5°C", "minus 5 degrees Celsius"},
		{"down -5°C today", "down minus 5 degrees Celsius today"},
		{"(-5°C)", "(minus 5 degrees Celsius)"},
		{"-5km", "minus 5 kilometers"},
		{"-5m", "minus 5 meters"},
		{"-9.8 m/s", "minus 9.8 meters per second"},
		{"-100 km/h", "minus 100 kilometers per hour"},
		{"+/-0.5°C", "+/-0.5 degrees Celsius"},
		{"-10–-5°C", "minus 10 to minus 5 degrees Celsius"},
		{"−5–10°C", "minus 5 to 10 degrees Celsius"},
		{"-5km–-2km", "minus 5 kilometers to minus 2 kilometers"},
		{"10 - 5km", "10 to 5 kilometers"},
		{"Distance - 5km left", "Distance - 5 kilometers left"},
		{"COVID-19", "COVID-19"},

		{"Limit is 100 km/h", "Limit is 100 kilometers per hour"},
		{"at 50km/h", "at 50 kilometers per hour"},
		{"1 km/h", "1 kilometer per hour"},
		{"wind at 9.8 m/s", "wind at 9.8 meters per second"},
		{"5m/s", "5 meters per second"},
		{"100 KM/H", "100 kilometers per hour"},
		{"80 km/hr", "80 kilometers per hour"},
		{"80 km/hour", "80 kilometers per hour"},
		{"30 ft/s", "30 feet per second"},
		{"5m/sec", "5 meters per second"},
		{"2 L/min", "2 liters per minute"},
		{"100 MB/s", "100 megabytes per second"},
		{"Limit is 100 km / h", "Limit is 100 kilometers per hour"},
		{"at 50km / h", "at 50 kilometers per hour"},
		{"80 km/ h", "80 kilometers per hour"},
		{"80 km /h", "80 kilometers per hour"},
		{"wind at 9.8 m / s", "wind at 9.8 meters per second"},
		{"5 m / sec", "5 meters per second"},
		{"2 L / min", "2 liters per minute"},
		{"100 MB / s", "100 megabytes per second"},

		{"It weighs 10 lbs", "It weighs 10 pounds"},
		{"a 25lbs bag", "a 25 pounds bag"},
		{"2.5 LBS", "2.5 pounds"},
		{"1 lbs", "1 pound"},
		{"10 lb", "10 pounds"},

		{"only .1km left", "only 0.1 kilometers left"},
		{".5 kg of flour", "0.5 kilograms of flour"},
		{"-.5°C", "minus 0.5 degrees Celsius"},

		{"The bag is 20 kgs", "The bag is 20 kilograms"},
		{"It is 5kms away", "It is 5 kilometers away"},
		{"Give me 5 mins", "Give me 5 minutes"},
		{"Wait 30 secs", "Wait 30 seconds"},
		{"5 hrs later", "5 hours later"},
		{"in 30 sec", "in 30 seconds"},
		{"in 5 min", "in 5 minutes"},
		{"in 2 hr", "in 2 hours"},
		{"at 5 km/h", "at 5 kilometers per hour"},
		{"at 10 m/s", "at 10 meters per second"},
		{"a 5-10kgs bag", "a 5 to 10 kilograms bag"},
		{"1 kgs left", "1 kilogram left"},
		{"5 minor issues", "5 minor issues"},
		{"3 seconds", "3 seconds"},
		{"2 hours", "2 hours"},
		{"1 in 5", "1 in 5"},
		{"5 minimum", "5 minimum"},
		{"7 section", "7 section"},
		{"5 kms/h", "5 kilometers per hour"},
		{"30 sec/min", "30 seconds per minute"},
		{"1 min left", "1 minute left"},
		{"1 hr", "1 hour"},
		{"5 Mins", "5 minutes"},
		{"2.5 hrs", "2.5 hours"},
	})
	run(t, "en-IN", ExpandUnits(EnIN), []tcase{
		{"20-25°C", "20 to 25 degrees Celsius"},
		{"-5km", "minus 5 kilometers"},
		{"100 km/h", "100 kilometers per hour"},
	})
	run(t, "hi-IN", ExpandUnits(HiIN), []tcase{
		{"-5km दूर", "-5km दूर"},
	})
}

func TestUnitsAndNumbersAgreeOnDecimals(t *testing.T) {
	f := NewChain(ExpandUnits(EnUS), ExpandNumbers(EnUS, 0))
	run(t, "units+numbers", f, []tcase{
		{"2.0km left", "two point zero kilometers left"},
		{"1.5km left", "one point five kilometers left"},
		{".1km left", "zero point one kilometers left"},
	})
}

func TestCurrencyMinusSubCentAndGrouping(t *testing.T) {
	run(t, "en-US", ExpandCurrency(EnUS), []tcase{
		{"Calls are $0.0085 per minute", "Calls are zero point zero zero eight five dollars per minute"},
		{"$0.005", "zero point zero zero five dollars"},
		{"€0.001", "zero point zero zero one euros"},
		{"$0.015", "zero dollars and one cent"},
		{"$0.000", "zero dollars"},
		{"$0.00849", "zero point zero zero eight four nine dollars"},
		{"$0.0050", "zero point zero zero five dollars"},
		{"$1.005", "one point zero zero five dollars"},

		{"-$5", "minus five dollars"},
		{"Your balance is -$2.50", "Your balance is minus two dollars and fifty cents"},
		{"−€3", "minus three euros"},
		{"(-$5)", "(minus five dollars)"},
		{"Latte - $4.50", "Latte - four dollars and fifty cents"},

		{"The premium is ₹1,00,000 per year", "The premium is one hundred thousand rupees per year"},
		{"₹2,50,000.50", "two hundred and fifty thousand rupees and fifty paise"},
		{"₹1,23,45,678", "twelve million, three hundred and forty-five thousand, six hundred and seventy-eight rupees"},
		{"$1,234,567", "one million, two hundred and thirty-four thousand, five hundred and sixty-seven dollars"},
		{"₹12,34,567m", "one million, two hundred and thirty-four thousand, five hundred and sixty-seven million rupees"},

		{"₹2 crore", "two crore rupees"},
		{"₹1.5 crore", "one point five crore rupees"},
		{"₹5 lakh", "five lakh rupees"},
		{"₹2.5 lakh", "two point five lakh rupees"},
		{"₹5 lakhs", "five lakh rupees"},
		{"₹2 crores", "two crore rupees"},
		{"₹2.5 lac", "two point five lakh rupees"},
		{"₹1.5cr", "one point five crore rupees"},
		{"₹1.5 lakh crore", "one point five lakh crore rupees"},
		{"₹45 lakh crores", "forty-five lakh crore rupees"},
		{"₹5 lakh crorepati", "five lakh rupees crorepati"},
		{"$5 thouſand", "five thouſand dollars"},
		{"The flat costs ₹1.5 crore in Pune.", "The flat costs one point five crore rupees in Pune."},
		{"₹5 lakeside", "five rupees lakeside"},

		{"Only $.99 today", "Only zero dollars and ninety-nine cents today"},
		{"£.50", "zero pounds and fifty pence"},
		{"-$.25", "minus zero dollars and twenty-five cents"},
		{"$.0085 per minute", "zero point zero zero eight five dollars per minute"},
		{"$.5m", "zero point five million dollars"},
		{"$.1.2", "$.1.2"},

		{"Rs 500", "five hundred rupees"},
		{"Rs. 500", "five hundred rupees"},
		{"Rs.500", "five hundred rupees"},
		{"Rs 2 crore", "two crore rupees"},
		{"Rs 2.5 lakh", "two point five lakh rupees"},
		{"Rs 42.50", "forty-two rupees and fifty paise"},
		{"cars 500", "cars 500"},
		{"Mrs 500", "Mrs 500"},
		{"Audi RS3 costs more", "Audi RS3 costs more"},
		{"RS232 port", "RS232 port"},
		{"RS 500", "RS 500"},
		{"rs 500", "rs 500"},
		{"-Rs 5", "minus five rupees"},
		{"-Rs 500", "minus five hundred rupees"},
		{"-Rsvp now", "-Rsvp now"},
		{"-RS 500", "-RS 500"},
	})
	run(t, "en-IN", ExpandCurrency(EnIN), []tcase{
		{"-₹500", "minus five hundred rupees"},
		{"₹0.005", "zero point zero zero five rupees"},
		{"Rs .50", "zero rupees and fifty paise"},
		{"₹1,00,000-₹2,00,000", "one lakh to two lakh rupees"},
	})
	run(t, "hi-IN", ExpandCurrency(HiIN), []tcase{
		{"−₹500", "माइनस पाँच सौ रुपये"},
		{"₹0.005", "शून्य दशमलव शून्य शून्य पाँच रुपये"},
		{"₹10-₹20", "दस से बीस रुपये"},
	})
}

func TestCurrencyRanges(t *testing.T) {
	run(t, "en-US", ExpandCurrency(EnUS), []tcase{
		{"$10-$20", "ten to twenty dollars"},
		{"€5–€8", "five to eight euros"},
		{"$150 - $200 a night", "one hundred and fifty to two hundred dollars a night"},
		{"$10 -$5", "ten dollars minus five dollars"},
		{"$10–$20", "ten to twenty dollars"},
		{"$10k-$20k", "ten thousand dollars to twenty thousand dollars"},
		{"₹1,00,000-₹2,00,000", "one hundred thousand to two hundred thousand rupees"},
		{"$10-20", "ten to twenty dollars"},
		{"€5–8 each", "five to eight euros each"},
		{"$1.50-2.50", "one dollar and fifty cents to two dollars and fifty cents"},
		{"$5M-10M", "five million dollars to ten million dollars"},
		{"$500k-1M", "five hundred thousand dollars to one million dollars"},
		{"$20-30 million", "twenty to thirty million dollars"},
		{"$2-3bn", "two to three billion dollars"},
		{"₹2-3 lakh crore", "two to three lakh crore rupees"},
		{"Rs 10-20", "ten to twenty rupees"},
		{"Rs 10-Rs 20", "ten to twenty rupees"},
		{"$10-20%", "ten dollars-20%"},
		{"$50-3-day pass", "fifty dollars-3-day pass"},
		{"$5–30–day pass", "five dollars–30–day pass"},
		{"$3-4 million-a-year", "three dollars-4 million-a-year"},
		{"$99-12 month plan", "ninety-nine dollars-12 month plan"},
		{"$50 - 2 nights", "fifty dollars - 2 nights"},
		{"$50 - 200 nights", "fifty dollars - 200 nights"},
		{"$100-2026-01-05", "one hundred dollars-2026-01-05"},
	})
}

func TestPhoneNumbersSkipDecimalsAndMoney(t *testing.T) {
	run(t, "en-US", ExpandPhoneNumbers(EnUS), []tcase{
		{"Pi is approximately 3.1415926535.", "Pi is approximately 3.1415926535."},
		{"Latitude 40.7127753000", "Latitude 40.7127753000"},
		{"The budget is $2500000000.", "The budget is $2500000000."},
		{"It cost ₹2500000000 to build", "It cost ₹2500000000 to build"},
		{"Call 1.800.555.1234 or 800.555.1234", "Call 1 8 0 0 5 5 5 1 2 3 4 or 8 0 0 5 5 5 1 2 3 4"},
	})
	run(t, "en-IN", ExpandPhoneNumbers(EnIN), []tcase{
		{"Pi is approximately 3.1415926535.", "Pi is approximately 3.1415926535."},
	})
}

func TestNumbersMinusGroupingAndDots(t *testing.T) {
	run(t, "cutoff", ExpandNumbers(EnUS, DefaultDigitCutoff), []tcase{
		{"-5", "minus five"},
		{"(-5)", "(minus five)"},
		{"It is -5 outside and -2.5 inside", "It is minus five outside and minus two point five inside"},
		{"−3", "minus three"},
		{"-2026", "minus 2 0 2 6"},
		{"5,000 people", "five thousand people"},
		{"10,000,000", "ten million"},
		{"12,345.5", "twelve thousand, three hundred and forty-five point five"},
		{"5000 people", "5 0 0 0 people"},
		{"1,00,000 people", "one hundred thousand people"},
		{"2,50,000", "two hundred and fifty thousand"},
		{"2,50,000.50", "two hundred and fifty thousand point five zero"},
		{"10,00,000", "one million"},
		{"1,23,45,678", "twelve million, three hundred and forty-five thousand, six hundred and seventy-eight"},
		{"-1,00,000", "minus one hundred thousand"},
		{"1, 20, 300", "one, twenty, three hundred"},
		{"1,2,3", "one,two,three"},
		{"10,20,30", "ten,twenty,thirty"},
		{"a .5 chance", "a zero point five chance"},
		{"a rate of .25", "a rate of zero point two five"},
		{"(.75)", "(zero point seven five)"},
		{"-.5", "minus zero point five"},
		{"version 1.2.3", "version 1.2.3"},
	})
	run(t, "no cutoff", ExpandNumbers(EnUS, 0), []tcase{
		{"5-10", "five to ten"},
		{"10 - 5", "ten - five"},
		{"COVID-19", "COVID-nineteen"},
		{"555-1234", "five hundred and fifty-five-one thousand, two hundred and thirty-four"},
		{"Update to version 1.2.3 today.", "Update to version 1.2.3 today."},
		{"Connect to 192.168.1.1 now", "Connect to 192.168.1.1 now"},
		{"It costs 3.5.", "It costs three point five."},
		{"The meeting is at 9:05 today.", "The meeting is at 9:05 today."},
		{"Doors open at 12:00.", "Doors open at 12:00."},
		{"It ran for 1:30:45", "It ran for 1:30:45"},
		{"Mix it 3:1 with water", "Mix it 3:1 with water"},
		{"Step 1: open 2 files", "Step one: open two files"},
	})
	run(t, "en-IN", ExpandNumbers(EnIN, DefaultDigitCutoff), []tcase{
		{"−3", "minus three"},
		{"5,000 people", "five thousand people"},
		{"10,00,000", "ten lakh"},
		{"a .5 chance", "a zero point five chance"},
	})
	run(t, "hi-IN", ExpandNumbers(HiIN, DefaultDigitCutoff), []tcase{
		{"−3", "माइनस तीन"},
		{"1,00,000 लोग", "एक लाख लोग"},
		{"Step 1: हाँ", "Step एक: हाँ"},
	})
}

func TestVoiceFormatterUpstreamCases(t *testing.T) {
	format := func(o VoiceFormatterOptions) *Chain {
		f, err := NewVoiceFormatter(o)
		if err != nil {
			t.Fatal(err)
		}
		return f
	}
	def := format(DefaultVoiceFormatterOptions(EnUS))
	run(t, "default", def, []tcase{
		{"Up 1.0%", "Up one percent"},
		{"The budget is $2500000000.", "The budget is two billion, five hundred million dollars."},
		{"charged -$5 last month", "charged minus five dollars last month"},
		{"down -5°C today", "down minus 5 degrees Celsius today"},
		{"It costs $10-20 a month", "It costs ten to twenty dollars a month"},
		{"$10-$20 or 5-10%", "ten to twenty dollars or 5 to ten percent"},
	})
	zeros := DefaultVoiceFormatterOptions(EnUS)
	zeros.PercentageTrailingZeros = true
	run(t, "zeros", format(zeros), []tcase{{"Up 1.0%", "Up one point zero percent"}})
	numbers := DefaultVoiceFormatterOptions(EnUS)
	numbers.ExpandNumbers = true
	run(t, "numbers", format(numbers), []tcase{{"Population is 1,00,000.", "Population is one hundred thousand."}})
}

func formatterFor(t *testing.T, loc *Locale, numbers bool) *Chain {
	t.Helper()
	o := DefaultVoiceFormatterOptions(loc)
	o.ExpandNumbers = numbers
	f, err := NewVoiceFormatter(o)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func TestDotBeforeDigitsAfterWordIsNotADecimal(t *testing.T) {
	run(t, "en-IN numbers", formatterFor(t, EnIN, true), []tcase{
		{"No.5 road", "No.five road"},
		{"Room no.12", "Room no.twelve"},
		{"wait...5 minutes", "wait...five minutes"},
		{"see pg.45", "see pg.forty-five"},
		{"approx.5 km", "approx.five kilometers"},
		{"wait...5 km", "wait...five kilometers"},
	})
	run(t, "en-IN", formatterFor(t, EnIN, false), []tcase{
		{"approx.5% off", "approx.five percent off"},
		{"wait...5% off", "wait...five percent off"},
		{"5 % and ₹ 500", "five percent and five hundred rupees"},
	})
	run(t, "hi-IN numbers", formatterFor(t, HiIN, true), []tcase{
		{"No.5 सड़क", "No.पाँच सड़क"},
	})
}

func TestHyphenBetweenNumbersNeverFuses(t *testing.T) {
	run(t, "en-IN", formatterFor(t, EnIN, true), []tcase{
		{"India won 30-7", "India won thirty to seven"},
		{"years 1990-2000", "years nineteen ninety to two thousand"},
		{"pages 20-5", "pages twenty to five"},
		{"pages 20–25", "pages twenty to twenty-five"},
		{"Covid-19", "Covid-nineteen"},
		{"1-2-3", "one-two-three"},
	})
	run(t, "en-US", formatterFor(t, EnUS, true), []tcase{
		{"India won 30-7", "India won thirty to seven"},
		{"years 1990-2000", "years nineteen ninety to two thousand"},
		{"Call 555-1234", "Call five hundred and fifty-five-one thousand, two hundred and thirty-four"},
	})
	run(t, "hi-IN", formatterFor(t, HiIN, true), []tcase{
		{"भारत 30-7 से जीता", "भारत तीस से सात से जीता"},
		{"1990-2000 तक", "उन्नीस सौ नब्बे से दो हज़ार तक"},
	})
}

func TestCurrencyWordAfterAmountNotRepeated(t *testing.T) {
	run(t, "en-IN", formatterFor(t, EnIN, false), []tcase{
		{"₹500 rupees", "five hundred rupees"},
		{"$5 dollars", "five dollars"},
		{"₹5 lakh rupees", "five lakh rupees"},
		{"₹1 rupees", "one rupee"},
		{"₹500 रुपये", "five hundred rupees"},
		{"₹500 rupees-worth", "five hundred rupees-worth"},
	})
	run(t, "en-US", formatterFor(t, EnUS, false), []tcase{
		{"€3 Euros", "three euros"},
		{"£2 pounds of sugar", "two pounds of sugar"},
	})
	run(t, "hi-IN", formatterFor(t, HiIN, false), []tcase{
		{"₹500 रुपये", "पाँच सौ रुपये"},
		{"₹500 rupees", "पाँच सौ रुपये"},
		{"₹1 रुपया", "एक रुपया"},
	})
}

func TestIndianTollFreeAndDevanagariDigits(t *testing.T) {
	run(t, "en-IN", formatterFor(t, EnIN, true), []tcase{
		{"Dial 1800 11 4000", "Dial 1 8 0 0 1 1 4 0 0 0"},
		{"Dial 1800-180-1111", "Dial 1 8 0 0 1 8 0 1 1 1 1"},
		{"Dial 1860 500 1234", "Dial 1 8 6 0 5 0 0 1 2 3 4"},
		{"Pay ₹५००", "Pay five hundred rupees"},
	})
	run(t, "hi-IN", formatterFor(t, HiIN, true), []tcase{
		{"1800 11 4000 पर कॉल करें", "एक आठ शून्य शून्य एक एक चार शून्य शून्य शून्य पर कॉल करें"},
		{"कीमत ₹५०० है", "कीमत पाँच सौ रुपये है"},
		{"५ लोग", "पाँच लोग"},
		{"OTP ४८२९१६ है", "O T P चार आठ दो नौ एक छह है"},
	})
}

func TestAdversarialReadings(t *testing.T) {
	run(t, "en-US", formatterFor(t, EnUS, true), []tcase{
		{"FY 2024-25 results", "F Y twenty twenty-four to twenty-five results"},
		{"The 2024-25 season", "The twenty twenty-four to twenty-five season"},
		{"Meet at 10:30 am", "Meet at ten thirty A M"},
		{"Open 9am-5pm", "Open nine A M to five P M"},
		{"Call at 9.30 pm", "Call at nine thirty P M"},
		{"Update to v2.3.1", "Update to v2.3.1"},
		{"Server 10.0.0.1:8080", "Server 10.0.0.1:8080"},
		{"Score was 3-2", "Score was three to two"},
		{"India 245/6 in 50 overs", "India 245/6 in fifty overs"},
		{"Growth of 12.5%", "Growth of twelve point five percent"},
		{"Up 0.25 percent", "Up zero point two five percent"},
		{"Rs 1.5 crore", "one point five crore rupees"},
		{"₹2.5 lakh to ₹3 lakh", "two point five lakh rupees to three lakh rupees"},
		{"₹10,00,000", "one million rupees"},
		{"₹ 1,23,456.78", "one hundred and twenty-three thousand, four hundred and fifty-six rupees and seventy-eight paise"},
		{"Rs.1,00,000/-", "one hundred thousand rupees"},
		{"₹50k", "fifty thousand rupees"},
		{"aapka bill ₹1,250 hai", "aapka bill one thousand, two hundred and fifty rupees hai"},
		{"आपका बिल ₹1,250 है", "आपका बिल one thousand, two hundred and fifty rupees है"},
		{"10% छूट", "ten percent छूट"},
		{"-5°C है", "minus five degrees Celsius है"},
		{"2-3 दिन में", "two to three दिन में"},
		{"Step 1: open", "Step one: open"},
		{"Mix 3:1", "Mix 3:1"},
		{"12/05/2024 ko", "December 5th, twenty twenty-four ko"},
		{"Pay by 05-06-2024", "Pay by May 6th, twenty twenty-four"},
		{"Due 2024-06-05", "Due June 5th, twenty twenty-four"},
		{"Pin 560001", "Pin 5 6 0 0 0 1"},
		{"Order #12345", "Order #1 2 3 4 5"},
		{"1st, 2nd and 3rd", "1st, 2nd and 3rd"},
		{"Temperature 37.5°C", "Temperature thirty-seven point five degrees Celsius"},
		{"Speed 60 km/h", "Speed sixty kilometers per hour"},
		{"Weight 5kg", "Weight five kilograms"},
		{"Size 32GB", "Size thirty-two gigabytes"},
		{"Battery 80%", "Battery eighty percent"},
		{"-3.5%", "minus three point five percent"},
		{"between 5 and 10", "between five and ten"},
		{"Rs 499 only", "four hundred and ninety-nine rupees only"},
		{"$1,000-$2,000", "one thousand to two thousand dollars"},
		{"₹999-₹1,499", "nine hundred and ninety-nine to one thousand, four hundred and ninety-nine rupees"},
		{"EMI ₹5,000/month", "E M I five thousand rupees/month"},
		{"Interest 7.5% p.a.", "Interest seven point five percent p.a."},
		{"Dial 100", "Dial one hundred"},
		{"Dial 112 now", "Dial one hundred and twelve now"},
		{"Call 1800-123-4567", "Call 1 8 0 0 1 2 3 4 5 6 7"},
		{"Win 2-0", "Win two to zero"},
		{"Ages 18-25", "Ages eighteen to twenty-five"},
		{"Rooms 101-110", "Rooms one hundred and one to one hundred and ten"},
		{"No. 7 Park Street", "No. seven Park Street"},
		{"Plot no.45", "Plot no.forty-five"},
		{"...and 3 more", "...and three more"},
		{"Year 2025", "Year two thousand and twenty-five"},
		{"Version 2.0", "Version two point zero"},
		{"0.5 kg", "zero point five kilograms"},
		{"3 x 4", "three x four"},
		{"₹0.50", "zero rupees and fifty paise"},
		{"PNR 4521367890", "P N R 4 5 2 1 3 6 7 8 9 0"},
	})
	run(t, "en-IN", formatterFor(t, EnIN, true), []tcase{
		{"FY 2024-25 results", "F Y twenty twenty-four to twenty-five results"},
		{"The 2024-25 season", "The twenty twenty-four to twenty-five season"},
		{"Meet at 10:30 am", "Meet at ten thirty A M"},
		{"Open 9am-5pm", "Open nine A M to five P M"},
		{"Call at 9.30 pm", "Call at nine thirty P M"},
		{"Update to v2.3.1", "Update to v2.3.1"},
		{"Server 10.0.0.1:8080", "Server 10.0.0.1:8080"},
		{"Score was 3-2", "Score was three to two"},
		{"India 245/6 in 50 overs", "India 245/6 in fifty overs"},
		{"Call 98765 43210", "Call 9 8 7 6 5 4 3 2 1 0"},
		{"Call +91-98765-43210", "Call 9 1 9 8 7 6 5 4 3 2 1 0"},
		{"Call 022-2345-6789", "Call 0 2 2 2 3 4 5 6 7 8 9"},
		{"Growth of 12.5%", "Growth of twelve point five percent"},
		{"Up 0.25 percent", "Up zero point two five percent"},
		{"Rs 1.5 crore", "one point five crore rupees"},
		{"₹2.5 lakh to ₹3 lakh", "two point five lakh rupees to three lakh rupees"},
		{"₹10,00,000", "ten lakh rupees"},
		{"₹ 1,23,456.78", "one lakh twenty-three thousand four hundred and fifty-six rupees and seventy-eight paise"},
		{"Rs.1,00,000/-", "one lakh rupees"},
		{"₹50k", "fifty thousand rupees"},
		{"aapka bill ₹1,250 hai", "aapka bill one thousand two hundred and fifty rupees hai"},
		{"आपका बिल ₹1,250 है", "आपका बिल one thousand two hundred and fifty rupees है"},
		{"10% छूट", "ten percent छूट"},
		{"-5°C है", "minus five degrees Celsius है"},
		{"2-3 दिन में", "two to three दिन में"},
		{"Step 1: open", "Step one: open"},
		{"Mix 3:1", "Mix 3:1"},
		{"12/05/2024 ko", "12th May twenty twenty-four ko"},
		{"Pay by 05-06-2024", "Pay by 5th June twenty twenty-four"},
		{"Due 2024-06-05", "Due 5th June twenty twenty-four"},
		{"Pin 560001", "Pin 5 6 0 0 0 1"},
		{"Order #12345", "Order #1 2 3 4 5"},
		{"1st, 2nd and 3rd", "1st, 2nd and 3rd"},
		{"Temperature 37.5°C", "Temperature thirty-seven point five degrees Celsius"},
		{"Speed 60 km/h", "Speed sixty kilometers per hour"},
		{"Weight 5kg", "Weight five kilograms"},
		{"Size 32GB", "Size thirty-two gigabytes"},
		{"Battery 80%", "Battery eighty percent"},
		{"-3.5%", "minus three point five percent"},
		{"between 5 and 10", "between five and ten"},
		{"Rs 499 only", "four hundred and ninety-nine rupees only"},
		{"$1,000-$2,000", "one thousand to two thousand dollars"},
		{"₹999-₹1,499", "nine hundred and ninety-nine to one thousand four hundred and ninety-nine rupees"},
		{"EMI ₹5,000/month", "E M I five thousand rupees/month"},
		{"Interest 7.5% p.a.", "Interest seven point five percent p.a."},
		{"Dial 100", "Dial one hundred"},
		{"Dial 112 now", "Dial one hundred and twelve now"},
		{"Call 1800-123-4567", "Call 1 8 0 0 1 2 3 4 5 6 7"},
		{"Win 2-0", "Win two to zero"},
		{"Ages 18-25", "Ages eighteen to twenty-five"},
		{"Rooms 101-110", "Rooms one hundred and one to one hundred and ten"},
		{"No. 7 Park Street", "No. seven Park Street"},
		{"Plot no.45", "Plot no.forty-five"},
		{"...and 3 more", "...and three more"},
		{"Year 2025", "Year two thousand and twenty-five"},
		{"Version 2.0", "Version two point zero"},
		{"0.5 kg", "zero point five kilograms"},
		{"3 x 4", "three x four"},
		{"₹0.50", "zero rupees and fifty paise"},
		{"PNR 4521367890", "P N R 4 5 2 1 3 6 7 8 9 0"},
	})
	run(t, "hi-IN", formatterFor(t, HiIN, true), []tcase{
		{"FY 2024-25 results", "F Y दो हज़ार चौबीस से पच्चीस results"},
		{"The 2024-25 season", "The दो हज़ार चौबीस से पच्चीस season"},
		{"Meet at 10:30 am", "Meet at सुबह साढ़े दस बजे"},
		{"Open 9am-5pm", "Open सुबह नौ बजे से शाम पाँच बजे"},
		{"Call at 9.30 pm", "Call at रात साढ़े नौ बजे"},
		{"Update to v2.3.1", "Update to v2.3.1"},
		{"Server 10.0.0.1:8080", "Server 10.0.0.1:8080"},
		{"Score was 3-2", "Score was तीन से दो"},
		{"India 245/6 in 50 overs", "India 245/6 in पचास overs"},
		{"Call 98765 43210", "Call नौ आठ सात छह पाँच चार तीन दो एक शून्य"},
		{"Call +91-98765-43210", "Call नौ एक नौ आठ सात छह पाँच चार तीन दो एक शून्य"},
		{"Call 022-2345-6789", "Call शून्य दो दो दो तीन चार पाँच छह सात आठ नौ"},
		{"Growth of 12.5%", "Growth of बारह दशमलव पाँच प्रतिशत"},
		{"Up 0.25 percent", "Up शून्य दशमलव दो पाँच percent"},
		{"Rs 1.5 crore", "एक दशमलव पाँच करोड़ रुपये"},
		{"₹2.5 lakh to ₹3 lakh", "दो दशमलव पाँच लाख रुपये से तीन लाख रुपये"},
		{"₹10,00,000", "दस लाख रुपये"},
		{"₹ 1,23,456.78", "एक लाख तेईस हज़ार चार सौ छप्पन रुपये और अठहत्तर पैसे"},
		{"Rs.1,00,000/-", "एक लाख रुपये"},
		{"₹50k", "पचास हज़ार रुपये"},
		{"aapka bill ₹1,250 hai", "aapka bill एक हज़ार दो सौ पचास रुपये hai"},
		{"आपका बिल ₹1,250 है", "आपका बिल एक हज़ार दो सौ पचास रुपये है"},
		{"10% छूट", "दस प्रतिशत छूट"},
		{"2-3 दिन में", "दो से तीन दिन में"},
		{"Step 1: open", "Step एक: open"},
		{"Mix 3:1", "Mix 3:1"},
		{"12/05/2024 ko", "बारह मई दो हज़ार चौबीस ko"},
		{"Pay by 05-06-2024", "Pay by पाँच जून दो हज़ार चौबीस"},
		{"Due 2024-06-05", "Due पाँच जून दो हज़ार चौबीस"},
		{"Pin 560001", "Pin पाँच छह शून्य शून्य शून्य एक"},
		{"Order #12345", "Order #एक दो तीन चार पाँच"},
		{"1st, 2nd and 3rd", "1st, 2nd and 3rd"},
		{"Battery 80%", "Battery अस्सी प्रतिशत"},
		{"-3.5%", "माइनस तीन दशमलव पाँच प्रतिशत"},
		{"between 5 and 10", "between पाँच and दस"},
		{"Rs 499 only", "चार सौ निन्यानवे रुपये only"},
		{"$1,000-$2,000", "एक हज़ार से दो हज़ार डॉलर"},
		{"₹999-₹1,499", "नौ सौ निन्यानवे से एक हज़ार चार सौ निन्यानवे रुपये"},
		{"EMI ₹5,000/month", "E M I पाँच हज़ार रुपये/month"},
		{"Interest 7.5% p.a.", "Interest सात दशमलव पाँच प्रतिशत p.a."},
		{"Dial 100", "Dial एक सौ"},
		{"Dial 112 now", "Dial एक सौ बारह now"},
		{"Call 1800-123-4567", "Call एक आठ शून्य शून्य एक दो तीन चार पाँच छह सात"},
		{"Win 2-0", "Win दो से शून्य"},
		{"Ages 18-25", "Ages अठारह से पच्चीस"},
		{"Rooms 101-110", "Rooms एक सौ एक से एक सौ दस"},
		{"No. 7 Park Street", "No. सात Park Street"},
		{"Plot no.45", "Plot no.पैंतालीस"},
		{"...and 3 more", "...and तीन more"},
		{"Year 2025", "Year दो हज़ार पच्चीस"},
		{"Version 2.0", "Version दो दशमलव शून्य"},
		{"3 x 4", "तीन x चार"},
		{"₹0.50", "पचास पैसे"},
		{"PNR 4521367890", "P N R चार पाँच दो एक तीन छह सात आठ नौ शून्य"},
	})
}

func TestYearSpansTimeRangesAndDotTimes(t *testing.T) {
	run(t, "en-US cutoff", ExpandNumbers(EnUS, DefaultDigitCutoff), []tcase{
		{"FY 2026-27", "FY twenty twenty-six to twenty-seven"},
		{"1999–2001", "nineteen ninety-nine to two thousand and one"},
		{"2024-25-26", "two thousand and twenty-four-twenty-five-twenty-six"},
		{"2024-01-05", "two thousand and twenty-four-0 1-0 5"},
	})
	run(t, "en-IN times", NormalizeTimes(EnIN), []tcase{
		{"Open 9am-5pm", "Open nine A M to five P M"},
		{"from 9.30 am", "from nine thirty A M"},
		{"rate 9.30 today", "rate 9.30 today"},
	})
	run(t, "hi-IN times", NormalizeTimes(HiIN), []tcase{
		{"9am–5pm", "सुबह नौ बजे से शाम पाँच बजे"},
	})
}
