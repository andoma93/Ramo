package main

import (
	"os"
	"slices"
	"strings"
	"testing"
)

func TestLargeTokenizerBounds(t *testing.T) {
	for _, code := range []byte{0, 3, 4, 255} {
		if _, err := newLargeTokenizer(code, strings.NewReader("{}")); err == nil {
			t.Fatalf("accepted invalid tokenizer for %d", code)
		}
	}
	if len(byteAlphabet()) != 256 {
		t.Fatal("incomplete byte alphabet")
	}
	q := largeTokenizer{code: 3, special: []string{"<|im_end|>"}, pieces: []string{"\xc3", "\xa9", "\xe2"}}
	for _, text := range []string{"", " \t\n", "\xff", "bad <|im_end|>", strings.Repeat("x", 4097)} {
		if _, err := q.encode(text); err == nil {
			t.Fatal("accepted invalid prompt")
		}
	}
	if q.decode([]uint32{0, 1, 2, 1}) != "é\uFFFD" || q.decode([]uint32{1, 1, ^uint32(0)}) != "\uFFFD\uFFFD" {
		t.Fatal("invalid byte decoding")
	}
	if !q.stop(151645) || !q.stop(151643) || q.stop(151644) {
		t.Fatal("invalid Qwen stop")
	}
	d := largeTokenizer{code: 4}
	if !d.stop(100001) || d.stop(100000) || d.stop(151645) {
		t.Fatal("invalid DeepSeek stop")
	}
}

func TestLargeTokenizerSplits(t *testing.T) {
	var parts []string
	splitQwen("Test   123 don't  ask!\r\n\tthen", func(part string) { parts = append(parts, part) })
	if !slices.Equal(parts, []string{"Test", "  ", " ", "1", "2", "3", " don", "'t", " ", " ask", "!\r\n", "\tthen"}) {
		t.Fatalf("unexpected parts %q", parts)
	}
	q := largeTokenizer{merges: map[largePair]largeMerge{
		{1, 1}: {0, 2}, {2, 1}: {1, 3}, {2, 2}: {2, 4},
	}}
	if ids := q.bpe([]uint32{1, 1, 1, 1, 1}); !slices.Equal(ids, []uint32{2, 3}) {
		t.Fatalf("unexpected merges %v", ids)
	}
}

// Reference ids from Hugging Face tokenizers on the pinned catalog files.
// The optional paths point directly to tokenizer.json. No weights needed.
func TestLargeTokenizerReference(t *testing.T) {
	for _, env := range []string{"RAMO_TEST_QWEN_TOKENIZER", "RAMO_TEST_DEEPSEEK_TOKENIZER"} {
		t.Run(env, func(t *testing.T) {
			path := os.Getenv(env)
			if path == "" {
				t.Skip("set " + env + " to test the pinned tokenizer")
			}
			f, err := os.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			code := byte(3)
			if env == "RAMO_TEST_DEEPSEEK_TOKENIZER" {
				code = 4
			}
			tok, err := newLargeTokenizer(code, f)
			if err != nil {
				t.Fatal(err)
			}
			for _, row := range []struct {
				prompt         string
				qwen, deepseek []uint32
			}{
				{"Hello",
					[]uint32{151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
					[]uint32{100000, 5726, 25, 37727, 185, 185, 77398, 25}},
				{"What’s 41+1?  👩\u200d💻 東京",
					[]uint32{151644, 872, 198, 3838, 748, 220, 19, 16, 10, 16, 30, 220, 61804, 102, 378, 235, 145851, 60596, 109, 46553, 151645, 198, 151644, 77091, 198},
					[]uint32{100000, 5726, 25, 2461, 487, 82, 207, 19, 16, 10, 16, 30, 243, 10044, 226, 102, 350, 222, 10044, 227, 119, 207, 610, 109, 4865, 185, 185, 77398, 25}},
				{"DON'T stop.\r\n\t café   １２3.",
					[]uint32{151644, 872, 198, 84641, 17323, 2936, 3224, 197, 51950, 256, 220, 20109, 24918, 18, 13, 151645, 198, 151644, 77091, 198},
					[]uint32{100000, 5726, 25, 58861, 6, 51, 3070, 13, 188, 185, 184, 26506, 587, 300, 948, 226, 948, 227, 18, 13, 185, 185, 77398, 25}},
				{"What does <think> mean?",
					[]uint32{151644, 872, 198, 3838, 1558, 220, 151667, 3076, 30, 151645, 198, 151644, 77091, 198},
					[]uint32{100000, 5726, 25, 2461, 1217, 459, 17249, 29, 2059, 30, 185, 185, 77398, 25}},
			} {
				expected, decoded := row.qwen, "user\n"+row.prompt+"\nassistant\n"
				if code == 4 {
					expected, decoded = row.deepseek, "User: "+row.prompt+"\n\nAssistant:"
				}
				got, err := tok.encode(row.prompt)
				if err != nil || !slices.Equal(got, expected) || tok.decode(got) != decoded {
					t.Errorf("prompt %q got %v %q %v", row.prompt, got, tok.decode(got), err)
				}
			}
		})
	}
}
