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

package infinity

import (
	"testing"

	"ragflow/internal/common"

	infinity "github.com/infiniflow/infinity-go-sdk"
)

func TestAuxEmbeddingRowTransform(t *testing.T) {
	chunks := []map[string]interface{}{
		{
			"id": "c1",
			common.SparseVectorColumnName: map[string]any{
				"indices": []any{float64(9), float64(3)},
				"values":  []any{0.7, 1.2},
			},
			common.MultiVectorColumnName: [][]float64{{0.5, 0.25}},
		},
	}
	wantS, wantM := batchAuxEmbeddingPresence(chunks)
	if !wantS || !wantM {
		t.Fatalf("expected both sparse and multi detected, got %v %v", wantS, wantM)
	}
	rows, err := prepareChunkRows(chunks, nil, "kb1", false)
	if err != nil {
		t.Fatal(err)
	}
	sv, ok := rows[0][common.SparseVectorColumnName].(infinity.SparseVector)
	if !ok || len(sv.Indices) != 2 || sv.Indices[0] != 3 || sv.Indices[1] != 9 {
		t.Fatalf("sparse column not converted to infinity.SparseVector: %#v", rows[0][common.SparseVectorColumnName])
	}
	mv, ok := rows[0][common.MultiVectorColumnName].([][]float64)
	if !ok || len(mv) != 1 || mv[0][0] != 0.5 {
		t.Fatalf("multivector column not converted to [][]float64: %#v", rows[0][common.MultiVectorColumnName])
	}

	// Empty multivector must be omitted (SDK rejects [][]float64{} as IntegerArray).
	emptyRows, err := prepareChunkRows([]map[string]interface{}{{
		"id": "c2", common.MultiVectorColumnName: [][]float64{},
	}}, nil, "kb1", false)
	if err != nil {
		t.Fatal(err)
	}
	if _, exists := emptyRows[0][common.MultiVectorColumnName]; exists {
		t.Fatal("empty multivector must be omitted from insert row")
	}
	cols := map[string]bool{"id": true}
	if err := (&Engine{mappingFileName: "infinity_mapping.json"}).dropUndeclaredFields("t", rows, cols); err != nil {
		t.Fatal(err)
	}
	if _, exists := rows[0][common.SparseVectorColumnName]; !exists {
		t.Fatal("dropUndeclaredFields must keep aux embedding columns")
	}
}
