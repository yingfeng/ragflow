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
	"testing"

	"ragflow/internal/common"
	"ragflow/internal/entity/models"

	infinity "github.com/infiniflow/infinity-go-sdk"
)

func TestAuxRetrievalRejectsNonInfinity(t *testing.T) {
	svc := &RetrievalService{docEngine: &localRerankDocEngine{engineType: "elasticsearch"}}
	if _, err := svc.Retrieval(t.Context(), &RetrievalRequest{
		Question: "test", SparseEmbeddingModel: &models.EmbeddingModel{},
	}); err == nil {
		t.Fatal("Retrieval must reject sparse model on non-Infinity engine")
	}
	if _, err := svc.Search(t.Context(), &RetrievalSearchRequest{
		Question: "test", MultiVectorEmbeddingModel: &models.EmbeddingModel{},
	}); err == nil {
		t.Fatal("Search must reject multivector model on non-Infinity engine")
	}
}

func TestBuildTensorRerankFusionAcceptedBySDK(t *testing.T) {
	fx := buildTensorRerankFusion([][]float64{{0.5, -0.25}, {0.1, 0.9}}, 100, 100)
	qb := infinity.NewQueryBuilder()
	if _, err := qb.Fusion(fx.Method, fx.TopN, fx.FusionParams); err != nil {
		t.Fatalf("SDK Fusion rejected match_tensor params: %v", err)
	}
	rrf := buildAuxRRFFusion(100)
	if _, err := qb.Fusion(rrf.Method, rrf.TopN, rrf.FusionParams); err != nil {
		t.Fatalf("SDK Fusion rejected rrf params: %v", err)
	}
}

func TestBuildSparseMatchFromData(t *testing.T) {
	data := &models.EmbeddingData{Sparse: &models.SparseEmbedding{Indices: []int{7, 1}, Values: []float64{2, 1}}}
	expr := buildSparseMatchFromData(common.SparseVectorColumnName, data, 50)
	if expr == nil || len(expr.Indices) != 2 || expr.Indices[0] != 1 || expr.TopN != 50 || expr.DistanceType != "ip" {
		t.Fatalf("unexpected sparse match expr: %+v", expr)
	}
}
