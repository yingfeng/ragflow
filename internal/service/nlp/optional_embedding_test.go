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

package nlp

import (
	"context"
	"testing"

	"ragflow/internal/common"
	"ragflow/internal/engine"
	"ragflow/internal/engine/types"
	modelModule "ragflow/internal/entity/models"
)

type countingAuxEmbedDriver struct {
	modelModule.ModelDriver
	calls int
	kind  string // "dense", "sparse", "multi"
}

func (d *countingAuxEmbedDriver) Embed(_ context.Context, _ *string, req modelModule.EmbedRequest, _ *modelModule.APIConfig, _ *modelModule.EmbeddingConfig, _ *common.ModelUsage) ([]modelModule.EmbeddingData, error) {
	d.calls++
	out := make([]modelModule.EmbeddingData, len(req.Texts))
	for i := range out {
		switch d.kind {
		case "sparse":
			out[i].Sparse = &modelModule.SparseEmbedding{Indices: []int{3, 9}, Values: []float64{0.5, 1.5}}
		case "multi":
			out[i].TokenEmbeddings = [][]float64{{0.1, 0.2}, {0.3, 0.4}}
		default:
			out[i].Embedding = []float64{0.1, 0.2, 0.3}
		}
	}
	return out, nil
}

func newCountingModel(kind, name string) (*modelModule.EmbeddingModel, *countingAuxEmbedDriver) {
	d := &countingAuxEmbedDriver{kind: kind}
	return modelModule.NewEmbeddingModel(d, &name, &modelModule.APIConfig{}, 0), d
}

func TestSearchDoesNotCallUnselectedEmbeddingServices(t *testing.T) {
	if GetQueryBuilder() == nil {
		globalQueryBuilder = NewQueryBuilder()
	}

	t.Run("pure BM25 dataset with auto method calls no model", func(t *testing.T) {
		eng := &retryCaptureEngine{engineType: string(engine.EngineInfinity), totals: []int64{1}}
		svc := NewRetrievalService(eng, nil)
		res, err := svc.Search(t.Context(), &RetrievalSearchRequest{
			Question: "quantum error correction", TenantIDs: []string{"t1"}, KbIDs: []string{"kb1"},
			Page: 1, PageSize: 5, EmbeddingModel: nil, AuxSearchMethod: AuxMethodAuto,
		})
		if err != nil {
			t.Fatalf("Search: %v", err)
		}
		if len(eng.requests) != 1 || len(eng.requests[0].MatchExprs) != 1 {
			t.Fatalf("expected 1 search with 1 BM25 expr, got %d calls: %#v", len(eng.requests), eng.requests)
		}
		if _, ok := eng.requests[0].MatchExprs[0].(*types.MatchTextExpr); !ok {
			t.Fatalf("expr[0] = %T, want *types.MatchTextExpr", eng.requests[0].MatchExprs[0])
		}
		_ = res
	})

	t.Run("method bm25 does not call sparse or multivector even when bound", func(t *testing.T) {
		eng := &retryCaptureEngine{engineType: string(engine.EngineInfinity), totals: []int64{1}}
		svc := NewRetrievalService(eng, nil)
		sparseModel, sparseDrv := newCountingModel("sparse", "sparse-model")
		multiModel, multiDrv := newCountingModel("multi", "multi-model")

		_, err := svc.Search(t.Context(), &RetrievalSearchRequest{
			Question: "quantum error correction", TenantIDs: []string{"t1"}, KbIDs: []string{"kb1"},
			Page: 1, PageSize: 5, EmbeddingModel: nil,
			SparseEmbeddingModel: sparseModel, MultiVectorEmbeddingModel: multiModel,
			AuxSearchMethod: AuxMethodBM25,
		})
		if err != nil {
			t.Fatalf("Search: %v", err)
		}
		if sparseDrv.calls != 0 || multiDrv.calls != 0 {
			t.Fatalf("bm25 method called unselected services: sparse=%d multi=%d", sparseDrv.calls, multiDrv.calls)
		}
		if len(eng.requests) != 1 || len(eng.requests[0].MatchExprs) != 1 {
			t.Fatalf("expected pure BM25 single expression, got %#v", eng.requests)
		}
		if _, ok := eng.requests[0].MatchExprs[0].(*types.MatchTextExpr); !ok {
			t.Fatalf("expr[0] = %T, want *types.MatchTextExpr", eng.requests[0].MatchExprs[0])
		}
	})

	t.Run("no dense with auto uses sparse and multivector but never dense", func(t *testing.T) {
		eng := &retryCaptureEngine{engineType: string(engine.EngineInfinity), totals: []int64{1}}
		svc := NewRetrievalService(eng, nil)
		sparseModel, sparseDrv := newCountingModel("sparse", "sparse-model")
		multiModel, multiDrv := newCountingModel("multi", "multi-model")

		_, err := svc.Search(t.Context(), &RetrievalSearchRequest{
			Question: "quantum error correction", TenantIDs: []string{"t1"}, KbIDs: []string{"kb1"},
			Page: 1, PageSize: 5, EmbeddingModel: nil,
			SparseEmbeddingModel: sparseModel, MultiVectorEmbeddingModel: multiModel,
			AuxSearchMethod: AuxMethodAuto,
		})
		if err != nil {
			t.Fatalf("Search: %v", err)
		}
		if sparseDrv.calls != 1 || multiDrv.calls != 1 {
			t.Fatalf("sparse/multi calls = %d/%d, want 1/1", sparseDrv.calls, multiDrv.calls)
		}
		last := eng.requests[len(eng.requests)-1]
		hasBM25, hasSparse, hasTensor, hasDense := false, false, false, false
		for _, expr := range last.MatchExprs {
			switch e := expr.(type) {
			case *types.MatchTextExpr:
				hasBM25 = true
			case *types.MatchSparseExpr:
				hasSparse = true
			case *types.MatchDenseExpr:
				hasDense = true
			case *types.FusionExpr:
				if e.Method == "match_tensor" {
					hasTensor = true
				}
			}
		}
		if !hasBM25 || !hasSparse || !hasTensor || hasDense {
			t.Fatalf("unexpected expression mix bm25=%v sparse=%v tensor=%v dense=%v: %#v",
				hasBM25, hasSparse, hasTensor, hasDense, last.MatchExprs)
		}
	})
}
