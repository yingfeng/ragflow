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
	"strings"
	"testing"

	"ragflow/internal/common"
	"ragflow/internal/entity/models"
	"ragflow/internal/ingestion/component/schema"
	"ragflow/internal/tokenizer"
)

func requireOptionalDenseTokenizerPool(t *testing.T) {
	t.Helper()
	if err := tokenizer.Init(nil); err != nil {
		t.Skipf("tokenizer pool unavailable: %v", err)
	}
}

func hasDenseVectorField(row map[string]any) bool {
	for k, v := range row {
		if strings.HasPrefix(k, "q_") && strings.HasSuffix(k, "_vec") && v != nil {
			return true
		}
	}
	return false
}

// When a dataset has no dense embedding model (resolver returns nil embedder and
// empty embdID), Tokenizer must not error or call any dense model, even though
// default search_method is [full_text, embedding]. Sparse/multivector still run.
func TestTokenizerInvoke_NoDenseModelRunsSparseMultiAndBM25(t *testing.T) {
	requireOptionalDenseTokenizerPool(t)

	resolverCalls := 0
	comp, err := NewTokenizerComponentWithResolver(nil, func(context.Context, string, string) (Embedder, string, error) {
		resolverCalls++
		return nil, "", nil // dataset has no dense embedding model
	})
	if err != nil {
		t.Fatalf("NewTokenizerComponentWithResolver: %v", err)
	}

	oldAux := DefaultAuxEmbedderResolver
	t.Cleanup(func() { DefaultAuxEmbedderResolver = oldAux })

	sparseCalls, multiCalls := 0, 0
	DefaultAuxEmbedderResolver = func(context.Context, string, string) (AuxEmbedFunc, AuxEmbedFunc, error) {
		return func(_ context.Context, texts []string) ([]models.EmbeddingData, error) {
				sparseCalls += len(texts)
				out := make([]models.EmbeddingData, len(texts))
				for i := range out {
					out[i].Sparse = &models.SparseEmbedding{Indices: []int{11, 42}, Values: []float64{0.7, 1.3}}
				}
				return out, nil
			}, func(_ context.Context, texts []string) ([]models.EmbeddingData, error) {
				multiCalls += len(texts)
				out := make([]models.EmbeddingData, len(texts))
				for i := range out {
					out[i].TokenEmbeddings = [][]float64{{0.1, 0.2}, {0.3, 0.4}}
				}
				return out, nil
			}, nil
	}

	out, err := comp.Invoke(t.Context(), nil, map[string]any{
		"tenant_id":     "tenant-1",
		"kb_id":         "kb-sparse-multi-only",
		"name":          "sample.txt",
		"output_format": "chunks",
		"chunks": []map[string]any{
			{"text": "quantum error correction codes"},
			{"text": "photosynthesis chlorophyll reactions"},
		},
	})
	if err != nil {
		t.Fatalf("Invoke without dense model: %v", err)
	}
	if resolverCalls != 1 {
		t.Fatalf("dense resolver calls = %d, want 1", resolverCalls)
	}
	if sparseCalls != 2 || multiCalls != 2 {
		t.Fatalf("aux calls sparse=%d multi=%d, want 2 and 2", sparseCalls, multiCalls)
	}

	rows, ok := schema.ChunkCarrierToMaps(out["chunks"])
	if !ok || len(rows) != 2 {
		t.Fatalf("chunks = %T len=%d, want 2 rows", out["chunks"], len(rows))
	}
	for i, row := range rows {
		if ltks, _ := row["content_ltks"].(string); strings.TrimSpace(ltks) == "" {
			t.Errorf("row[%d].content_ltks missing/empty: %#v", i, row["content_ltks"])
		}
		if hasDenseVectorField(row) {
			t.Errorf("row[%d] unexpectedly carries a dense q_*_vec vector: %#v", i, row)
		}
		if row[common.SparseVectorColumnName] == nil {
			t.Errorf("row[%d] missing q_sparse", i)
		}
		if row[common.MultiVectorColumnName] == nil {
			t.Errorf("row[%d] missing q_multivector", i)
		}
	}
}

// Pure BM25 dataset: no dense, no sparse, no multivector configured -> Invoke
// succeeds with tokenized text only and never touches any model service.
func TestTokenizerInvoke_PureBM25WithoutAnyEmbeddingModel(t *testing.T) {
	requireOptionalDenseTokenizerPool(t)

	comp, err := NewTokenizerComponentWithResolver(nil, func(context.Context, string, string) (Embedder, string, error) {
		return nil, "", nil
	})
	if err != nil {
		t.Fatalf("NewTokenizerComponentWithResolver: %v", err)
	}

	oldAux := DefaultAuxEmbedderResolver
	t.Cleanup(func() { DefaultAuxEmbedderResolver = oldAux })
	DefaultAuxEmbedderResolver = func(context.Context, string, string) (AuxEmbedFunc, AuxEmbedFunc, error) {
		return nil, nil, nil
	}

	out, err := comp.Invoke(t.Context(), nil, map[string]any{
		"tenant_id":     "tenant-1",
		"kb_id":         "kb-bm25-only",
		"name":          "bm25.txt",
		"output_format": "chunks",
		"chunks":        []map[string]any{{"text": "full text search only"}},
	})
	if err != nil {
		t.Fatalf("Invoke pure BM25: %v", err)
	}
	rows, ok := schema.ChunkCarrierToMaps(out["chunks"])
	if !ok || len(rows) != 1 {
		t.Fatalf("unexpected rows: %#v", out["chunks"])
	}
	row := rows[0]
	if ltks, _ := row["content_ltks"].(string); strings.TrimSpace(ltks) == "" {
		t.Fatalf("content_ltks missing: %#v", row["content_ltks"])
	}
	if hasDenseVectorField(row) || row[common.SparseVectorColumnName] != nil || row[common.MultiVectorColumnName] != nil {
		t.Fatalf("pure BM25 row carries embedding fields: %#v", row)
	}
}
