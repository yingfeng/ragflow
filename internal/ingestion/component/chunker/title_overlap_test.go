//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

package chunker

import (
	"strings"
	"testing"

	"ragflow/internal/ingestion/component/schema"
)

func titleOverlapInput() map[string]any {
	return map[string]any{
		"name": "overlap.md",
		"chunks": []map[string]any{
			{
				"text": strings.Join([]string{
					"# Alpha",
					"Alpha body sentence one with distinctive alpha marker.",
					"Alpha body sentence two with another alpha marker.",
					"# Beta",
					"Beta body sentence one with distinctive beta marker.",
					"Beta body sentence two with another beta marker.",
					"# Gamma",
					"Gamma body sentence one with distinctive gamma marker.",
					"Gamma body sentence two with another gamma marker.",
					"# Delta",
					"Delta body sentence one with distinctive delta marker.",
					"Delta body sentence two with another delta marker.",
					"# Epsilon",
					"Epsilon body sentence one with distinctive epsilon marker.",
					"Epsilon body sentence two with another epsilon marker.",
				}, "\n"),
				"doc_type_kwd": "text",
			},
		},
	}
}

func titleOverlapChunkTexts(t *testing.T, out map[string]any) []string {
	t.Helper()
	if errText := toString(out["_ERROR"]); errText != "" {
		t.Fatalf("unexpected _ERROR: %s", errText)
	}
	raw, ok := out["chunks"].([]map[string]any)
	if !ok {
		t.Fatalf("chunks type = %T, want []map[string]any", out["chunks"])
	}
	texts := make([]string, 0, len(raw))
	for _, ch := range raw {
		texts = append(texts, toString(ch["text"]))
	}
	return texts
}

// TestTitleChunkerOverlap_GroupAndHierarchy runs the real components with and
// without overlapped_percent and asserts that adjacent text chunks share the
// tail of the (original) previous chunk, while the token cap still holds.
func TestTitleChunkerOverlap_GroupAndHierarchy(t *testing.T) {
	for _, method := range []string{"group", "hierarchy"} {
		t.Run(method, func(t *testing.T) {
			baseParams := map[string]any{
				"method":          method,
				"levels":          [][]string{{`^# `}},
				"chunk_token_cap": 128,
				"hierarchy":       1,
			}
			plainComp, err := NewTitleChunker(baseParams)
			if err != nil {
				t.Fatalf("NewTitleChunker(overlap=0): %v", err)
			}
			plainOut, err := plainComp.Invoke(t.Context(), nil, titleOverlapInput())
			if err != nil {
				t.Fatalf("Invoke(overlap=0): %v", err)
			}
			plain := titleOverlapChunkTexts(t, plainOut)
			if len(plain) < 3 {
				t.Fatalf("expected at least 3 chunks, got %d: %q", len(plain), plain)
			}

			overlapParams := map[string]any{
				"method":             method,
				"levels":             [][]string{{`^# `}},
				"chunk_token_cap":    128,
				"hierarchy":          1,
				"overlapped_percent": 0.3, // fraction -> 30%
			}
			overlapComp, err := NewTitleChunker(overlapParams)
			if err != nil {
				t.Fatalf("NewTitleChunker(overlap=0.3): %v", err)
			}
			if pct := overlapComp.(*TitleChunkerComponent).param.OverlappedPercent; pct != 30 {
				t.Errorf("stored OverlappedPercent = %v, want 30", pct)
			}
			overlapOut, err := overlapComp.Invoke(t.Context(), nil, titleOverlapInput())
			if err != nil {
				t.Fatalf("Invoke(overlap=0.3): %v", err)
			}
			overlapped := titleOverlapChunkTexts(t, overlapOut)
			if len(overlapped) != len(plain) {
				t.Fatalf("chunk count changed: %d vs %d", len(overlapped), len(plain))
			}
			if overlapped[0] != plain[0] {
				t.Errorf("first chunk should be unchanged:\n got %q\nwant %q", overlapped[0], plain[0])
			}
			for i := 1; i < len(overlapped); i++ {
				tail := titleOverlapTail(plain[i-1], 30)
				if tail == "" {
					continue
				}
				wantPrefix := tail + "\n"
				if !strings.HasPrefix(overlapped[i], wantPrefix) {
					t.Errorf("chunk %d missing overlap prefix:\n got %q\nwant prefix %q", i, overlapped[i], wantPrefix)
				}
				if !strings.HasSuffix(overlapped[i], plain[i]) {
					t.Errorf("chunk %d lost its own content:\n got %q\nwant suffix %q", i, overlapped[i], plain[i])
				}
				if got := titleTokenCount(overlapped[i]); got > 128 {
					t.Errorf("chunk %d token count = %d, exceeds cap 128", i, got)
				}
			}
		})
	}
}

// TestTitleChunkerOverlap_ConfigNormalization pins fraction conversion,
// validation and Update preservation for the new TitleChunker parameter.
func TestTitleChunkerOverlap_ConfigNormalization(t *testing.T) {
	p := defaultsTitle()
	if err := p.Update(map[string]any{"overlapped_percent": 0.25}); err != nil {
		t.Fatalf("Update: %v", err)
	}
	if p.OverlappedPercent != 25 {
		t.Errorf("fraction 0.25 normalized to %v, want 25", p.OverlappedPercent)
	}
	if err := p.Update(map[string]any{"method": "group"}); err != nil {
		t.Fatalf("partial Update: %v", err)
	}
	if p.OverlappedPercent != 25 {
		t.Errorf("partial Update reset overlap to %v, want 25", p.OverlappedPercent)
	}
	for _, bad := range []float64{95, -1} {
		param := schema.TitleChunkerParam{}.Defaults()
		param.OverlappedPercent = bad
		if err := param.Validate(); err == nil {
			t.Errorf("Validate(%v) = nil, want error", bad)
		}
	}
	param := schema.TitleChunkerParam{}.Defaults()
	param.OverlappedPercent = 0.29
	if err := param.Validate(); err != nil {
		t.Fatalf("Validate(0.29): %v", err)
	}
	if param.OverlappedPercent != 29 {
		t.Errorf("Validate(0.29) normalized to %v, want 29", param.OverlappedPercent)
	}
}

// TestApplyTitleOverlap_MediaAndCap checks that media chunks break the overlap
// chain and that a small token cap trims the overlap prefix instead of
// violating the hard ceiling.
func TestApplyTitleOverlap_MediaAndCap(t *testing.T) {
	chunks := []map[string]any{
		{"text": "AAAA BBBB CCCC DDDD", "doc_type_kwd": "text"},
		{"text": "<table><tr><td>x</td></tr></table>", "doc_type_kwd": "table"},
		{"text": "EEEE FFFF GGGG HHHH", "doc_type_kwd": "text"},
		{"text": "IIII JJJJ KKKK LLLL", "doc_type_kwd": "text"},
	}
	got := applyTitleOverlap(chunks, 50, 0)
	if got[1]["text"] != chunks[1]["text"] {
		t.Errorf("table chunk should not receive overlap: %v", got[1]["text"])
	}
	if got[2]["text"] != chunks[2]["text"] {
		t.Errorf("text chunk after table should not receive overlap: %v", got[2]["text"])
	}
	wantTail := titleOverlapTail("EEEE FFFF GGGG HHHH", 50)
	if !strings.HasPrefix(toString(got[3]["text"]), wantTail+"\n") {
		t.Errorf("text chunk after text missing tail %q: got %q", wantTail, got[3]["text"])
	}

	// Cap trimming: cap=12 tokens must keep the final text within the cap.
	capped := applyTitleOverlap([]map[string]any{
		{"text": "alpha one two three four five six seven eight nine ten", "doc_type_kwd": "text"},
		{"text": "beta one two three four five", "doc_type_kwd": "text"},
	}, 50, 12)
	for i, ch := range capped {
		if n := titleTokenCount(toString(ch["text"])); n > 12 {
			t.Errorf("capped chunk %d has %d tokens > 12", i, n)
		}
	}
}
