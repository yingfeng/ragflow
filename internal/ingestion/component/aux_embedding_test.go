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

package component

import (
	"context"
	"encoding/json"
	"testing"

	"ragflow/internal/common"
	"ragflow/internal/entity/models"
	"ragflow/internal/ingestion/component/schema"
)

func TestAttachAuxEmbeddings(t *testing.T) {
	chunks := []schema.ChunkDoc{
		{ID: "1", Text: "alpha beta"},
		{ID: "2", Text: "gamma"},
	}
	resolver := func(ctx context.Context, tenantID, kbID string) (AuxEmbedFunc, AuxEmbedFunc, error) {
		if kbID != "kb-1" {
			t.Fatalf("unexpected kbID %s", kbID)
		}
		return func(ctx context.Context, texts []string) ([]models.EmbeddingData, error) {
				out := make([]models.EmbeddingData, len(texts))
				for i := range out {
					out[i].Sparse = &models.SparseEmbedding{Indices: []int{5, 2}, Values: []float64{1.5, 0.5}}
				}
				return out, nil
			}, func(ctx context.Context, texts []string) ([]models.EmbeddingData, error) {
				out := make([]models.EmbeddingData, len(texts))
				for i := range out {
					out[i].TokenEmbeddings = [][]float64{{0.1, 0.2}, {0.3, 0.4}}
				}
				return out, nil
			}, nil
	}
	out, err := attachAuxEmbeddings(context.Background(), "tenant-1", "kb-1", []string{"text"}, chunks, resolver)
	if err != nil {
		t.Fatal(err)
	}
	m := out[0].ToMap()
	b, _ := json.Marshal(m)
	var roundTrip map[string]any
	_ = json.Unmarshal(b, &roundTrip)
	sv, ok := common.ParseSparseVector(roundTrip[common.SparseVectorColumnName])
	if !ok || len(sv.Indices) != 2 || sv.Indices[0] != 2 || sv.Indices[1] != 5 {
		t.Fatalf("q_sparse lost in ToMap/JSON round trip: %v", roundTrip[common.SparseVectorColumnName])
	}
	mv := common.ParseMultiVector(roundTrip[common.MultiVectorColumnName])
	if len(mv) != 2 || mv[1][1] != 0.4 {
		t.Fatalf("q_multivector lost in ToMap/JSON round trip: %v", roundTrip[common.MultiVectorColumnName])
	}
}
