package main

import "testing"

// real journal lines from llama-server (Glimmer, 2026-12-20)
func TestLlamaTimingLines(t *testing.T) {
	p := `1766271274.470640 ps5 sh[11758]: 19.40.470.640 I slot print_timing: id  0 | task 9522 | prompt eval time =     786.33 ms /    49 tokens (   16.05 ms per token,    62.31 tokens per second)`
	e := `1766271274.470644 ps5 sh[11758]: 19.40.470.644 I slot print_timing: id  0 | task 9522 |        eval time =   12739.40 ms /   235 tokens (   54.44 ms per token,    18.37 tokens per second)`
	if m := lPromptRe.FindStringSubmatch(p); m == nil || m[1] != "49" || m[2] != "62.31" {
		t.Fatalf("prompt: %v", m)
	}
	if m := lEvalRe.FindStringSubmatch(e); m == nil || m[1] != "235" || m[2] != "18.37" {
		t.Fatalf("eval: %v", m)
	}
	if lEvalRe.MatchString(p) {
		t.Fatal("eval regex must not match the prompt line")
	}
}
