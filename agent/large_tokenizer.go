package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"regexp"
	"strings"
	"unicode/utf8"
)

// Only the two catalog tokenizers are supported. No remote code, template
// interpreter or external tokenizer service participates in a generation.
type largeTokenizer struct {
	code    byte
	singles [256]uint32
	merges  map[largePair]largeMerge
	pieces  []string
	special []string
	added   map[string]uint32
	splits  []*regexp.Regexp
}

type largePair struct{ left, right uint32 }
type largeMerge struct{ rank, token uint32 }

// ByteLevel uses printable Latin-1 directly and maps all remaining byte
// values to a contiguous block beginning at U+0100.
func byteAlphabet() map[rune]byte {
	out := make(map[rune]byte, 256)
	next := rune(256)
	for b := range 256 {
		r := rune(b)
		if b < 33 || b > 126 && b < 161 || b == 173 {
			r = next
			next++
		}
		out[r] = byte(b)
	}
	return out
}

func newLargeTokenizer(code byte, file io.Reader) (*largeTokenizer, error) {
	var size int64
	var digest string
	switch code {
	case 3: // Qwen3-30B-A3B-Instruct-2507
		size, digest = 11_422_654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
	case 4: // DeepSeek-V2-Lite-Chat
		size, digest = 4_607_451, "41f3bf64213da8c012d8bd0871a58a1fdf70463e8f08f110ddbb1082f529f669"
	default:
		return nil, errors.New("unsupported model tokenizer")
	}
	if file == nil {
		return nil, errors.New("missing tokenizer")
	}
	raw, err := io.ReadAll(io.LimitReader(file, size+1))
	if err != nil || int64(len(raw)) != size || fmt.Sprintf("%x", sha256.Sum256(raw)) != digest {
		return nil, errors.New("tokenizer does not match the selected model")
	}
	var data struct {
		Added []struct {
			ID      uint32
			Content string
			Special bool
		} `json:"added_tokens"`
		Pre struct {
			PreTokenizers []struct {
				Type    string
				Pattern struct{ Regex string }
			}
		} `json:"pre_tokenizer"`
		Model struct {
			Vocab  map[string]uint32
			Merges json.RawMessage
		}
	}
	if err := json.Unmarshal(raw, &data); err != nil {
		return nil, err
	}
	vocab := data.Model.Vocab
	t := &largeTokenizer{
		code: code, pieces: make([]string, len(vocab)+len(data.Added)),
		merges: make(map[largePair]largeMerge, len(vocab)), added: make(map[string]uint32),
	}
	alphabet := byteAlphabet()
	for text, id := range vocab {
		bytes := make([]byte, 0, len(text))
		for _, r := range text {
			bytes = append(bytes, alphabet[r])
		}
		t.pieces[id] = string(bytes)
		if len(bytes) == 1 {
			t.singles[bytes[0]] = id
		}
	}
	for _, entry := range data.Added {
		if entry.Special {
			t.special = append(t.special, entry.Content)
		} else {
			t.added[entry.Content] = entry.ID
			t.pieces[entry.ID] = entry.Content
		}
	}
	if code == 3 {
		var pairs [][2]string
		if err := json.Unmarshal(data.Model.Merges, &pairs); err != nil {
			return nil, err
		}
		for rank, pair := range pairs {
			t.merges[largePair{vocab[pair[0]], vocab[pair[1]]}] = largeMerge{uint32(rank), vocab[pair[0]+pair[1]]}
		}
	} else {
		var pairs []string
		if err := json.Unmarshal(data.Model.Merges, &pairs); err != nil {
			return nil, err
		}
		for rank, pair := range pairs {
			a, b, _ := strings.Cut(pair, " ")
			t.merges[largePair{vocab[a], vocab[b]}] = largeMerge{uint32(rank), vocab[a+b]}
		}
		// DeepSeek isolates matches at each successive split. A single
		// combined regexp would change mixed-script words and whitespace.
		for _, step := range data.Pre.PreTokenizers {
			switch step.Type {
			case "Split":
				pattern := strings.ReplaceAll(step.Pattern.Regex, "\\s", "["+largeSpace+"]")
				re, err := regexp.Compile(pattern)
				if err != nil {
					return nil, err
				}
				t.splits = append(t.splits, re)
			case "Digits":
				t.splits = append(t.splits, regexp.MustCompile("\\p{N}"))
			}
		}
	}
	return t, nil
}

// Qwen uses Unicode whitespace and a negative lookahead for a run of
// spaces before the next word. RE2 has no lookahead, so leave the last
// such space for the next match in splitQwen.
const largeSpace = "\\x09-\\x0d\\x{85}\\p{Z}"

var qwenPart = regexp.MustCompile("^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^" +
	largeSpace + "\\p{L}\\p{N}]+[\\r\\n]*|[" + largeSpace + "]*[\\r\\n]+|[" + largeSpace + "]+)")

func splitQwen(s string, emit func(string)) {
	for len(s) > 0 {
		part := qwenPart.FindString(s)
		if len(part) < len(s) && strings.TrimSpace(part) == "" && !strings.ContainsAny(part, "\r\n") {
			if _, n := utf8.DecodeLastRuneInString(part); len(part) > n {
				part = part[:len(part)-n]
			}
		}
		emit(part)
		s = s[len(part):]
	}
}

func splitDeepSeek(s string, steps []*regexp.Regexp, emit func(string)) {
	if len(s) == 0 {
		return
	}
	if len(steps) == 0 {
		emit(s)
		return
	}
	prev := 0
	for _, pair := range steps[0].FindAllStringIndex(s, -1) {
		splitDeepSeek(s[prev:pair[0]], steps[1:], emit)
		splitDeepSeek(s[pair[0]:pair[1]], steps[1:], emit)
		prev = pair[1]
	}
	splitDeepSeek(s[prev:], steps[1:], emit)
}

// Both pinned merge tables are topologically ordered. Replacing all
// non-overlapping occurrences of the best pair from left to right cannot
// introduce a lower-ranked merge during that pass.
func (t *largeTokenizer) bpe(ids []uint32) []uint32 {
	for len(ids) > 1 {
		var best largePair
		choice := largeMerge{rank: ^uint32(0)}
		for i := 1; i < len(ids); i++ {
			pair := largePair{ids[i-1], ids[i]}
			if candidate, ok := t.merges[pair]; ok && candidate.rank < choice.rank {
				best, choice = pair, candidate
			}
		}
		if choice.rank == ^uint32(0) {
			break
		}
		out := ids[:0]
		for i := 0; i < len(ids); i++ {
			if ids[i] == best.left && i+1 < len(ids) && ids[i+1] == best.right {
				out = append(out, choice.token)
				i++
			} else {
				out = append(out, ids[i])
			}
		}
		ids = out
	}
	return ids
}

// The Mac client supplies NFC for Qwen. DeepSeek preserves the original
// Unicode sequence. Reserve control tokens for the one-turn chat wrapper.
func (t *largeTokenizer) encode(user string) ([]uint32, error) {
	if len(user) > 4096 || !utf8.ValidString(user) || strings.TrimSpace(user) == "" {
		return nil, errors.New("invalid model prompt")
	}
	for _, marker := range t.special {
		if strings.Contains(user, marker) {
			return nil, errors.New("reserved marker in model prompt")
		}
	}
	var ids, scratch []uint32
	emit := func(part string) {
		scratch = scratch[:0]
		for i := 0; i < len(part); i++ {
			scratch = append(scratch, t.singles[part[i]])
		}
		ids = append(ids, t.bpe(scratch)...)
	}
	if t.code == 4 {
		ids = append(ids, 100000)
		splitDeepSeek("User: "+user+"\n\nAssistant:", t.splits, emit)
	} else {
		ids = append(ids, 151644)
		text := "user\n" + user
		for len(text) > 0 {
			// Non-special added tokens such as <think> are literal text.
			end, marker := len(text), ""
			for token := range t.added {
				if i := strings.Index(text, token); i >= 0 && i < end {
					end, marker = i, token
				}
			}
			splitQwen(text[:end], emit)
			if marker != "" {
				ids = append(ids, t.added[marker])
			}
			text = text[end+len(marker):]
		}
		ids = append(ids, 151645)
		splitQwen("\n", emit)
		ids = append(ids, 151644)
		splitQwen("assistant\n", emit)
	}
	return ids, nil
}

func (t *largeTokenizer) decode(tokens []uint32) string {
	var out strings.Builder
	for _, token := range tokens {
		if token < uint32(len(t.pieces)) {
			out.WriteString(t.pieces[token])
		}
	}
	text := out.String()
	if utf8.ValidString(text) {
		return text
	}
	// Match ByteLevel's lossy UTF-8 conversion. One unfinished character
	// gets one replacement, while unrelated invalid bytes stay separate.
	var decoded strings.Builder
	for len(text) > 0 {
		r, n := utf8.DecodeRuneInString(text)
		if r == utf8.RuneError && n == 1 {
			for n < len(text) && !utf8.FullRuneInString(text[:n+1]) {
				n++
			}
		}
		decoded.WriteRune(r)
		text = text[n:]
	}
	return decoded.String()
}

func (t *largeTokenizer) stop(token uint32) bool {
	if t.code == 4 {
		return token == 100001
	}
	return token == 151645 || token == 151643
}
