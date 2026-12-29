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

package common

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestNormalizeSparseVector(t *testing.T) {
	sv, ok := NormalizeSparseVector([]int{10, 2, 10, 5, 7, 0}, []float64{1.5, 0.5, 0.25, 0.0, -2, 3})
	if !ok {
		t.Fatal("expected non-empty sparse vector")
	}
	if !reflect.DeepEqual(sv.Indices, []int{0, 2, 10}) || !reflect.DeepEqual(sv.Values, []float64{3, 0.5, 1.75}) {
		t.Fatalf("unexpected normalized vector: %+v", sv)
	}
	if _, ok := NormalizeSparseVector(nil, nil); ok {
		t.Fatal("empty input must return ok=false")
	}
}

func TestParseSparseVectorJSONRoundTrip(t *testing.T) {
	raw := map[string]any{"q_sparse": map[string]any{"indices": []any{float64(3), float64(1)}, "values": []any{2.0, 1.0}}}
	b, _ := json.Marshal(raw)
	var decoded map[string]any
	_ = json.Unmarshal(b, &decoded)
	sv, ok := ParseSparseVector(decoded["q_sparse"])
	if !ok || !reflect.DeepEqual(sv.Indices, []int{1, 3}) {
		t.Fatalf("unexpected parsed sparse vector: %+v ok=%v", sv, ok)
	}
}

func TestParseMultiVector(t *testing.T) {
	in := []any{[]any{0.5, 1.0}, []float32{0.25, 0.75}}
	mv := ParseMultiVector(in)
	if len(mv) != 2 || mv[1][1] != float64(float32(0.75)) {
		t.Fatalf("unexpected multivector: %v", mv)
	}
	if ParseMultiVector([][]float64{}) != nil {
		t.Fatal("empty [][]float64 must yield nil so callers omit the field")
	}
}
