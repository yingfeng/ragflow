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
	"fmt"
	"testing"

	"ragflow/internal/common"
	"ragflow/internal/engine/types"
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

func TestResolveAuxSearchPlan(t *testing.T) {
	cases := []struct {
		method string
		want   AuxSearchPlan
	}{
		{"", AuxSearchPlan{BM25: true, Sparse: true, Dense: true, MultiVectorRerank: true}},
		{"AUTO", AuxSearchPlan{BM25: true, Sparse: true, Dense: true, MultiVectorRerank: true}},
		{AuxMethodBM25, AuxSearchPlan{BM25: true}},
		{AuxMethodBMSparse, AuxSearchPlan{BM25: true, Sparse: true}},
		{AuxMethodBM25MultiVector, AuxSearchPlan{BM25: true, MultiVectorRerank: true}},
		{AuxMethodBMSparseMultiVector, AuxSearchPlan{BM25: true, Sparse: true, MultiVectorRerank: true}},
		{AuxMethodSparse, AuxSearchPlan{Sparse: true}},
		{AuxMethodSparseMultiVector, AuxSearchPlan{Sparse: true, MultiVectorRerank: true}},
		{AuxMethodDenseBM25, AuxSearchPlan{BM25: true, Dense: true}},
		{AuxMethodDenseBM25MultiVector, AuxSearchPlan{BM25: true, Dense: true, MultiVectorRerank: true}},
		{AuxMethodDenseBMSparseMultiVector, AuxSearchPlan{BM25: true, Sparse: true, Dense: true, MultiVectorRerank: true}},
	}
	for _, tc := range cases {
		got, err := ResolveAuxSearchPlan(tc.method)
		if err != nil {
			t.Errorf("ResolveAuxSearchPlan(%q): %v", tc.method, err)
			continue
		}
		if got != tc.want {
			t.Errorf("ResolveAuxSearchPlan(%q) = %+v, want %+v", tc.method, got, tc.want)
		}
	}
	if _, err := ResolveAuxSearchPlan("bm25_unknown"); err == nil {
		t.Fatal("expected error for unknown aux search method")
	}
}

func TestAssembleAuxMatchExprs(t *testing.T) {
	matchText := "MATCH TEXT"
	sparseExpr := &types.MatchSparseExpr{VectorColumnName: common.SparseVectorColumnName}
	denseExpr := "MATCH DENSE"
	queryTensor := [][]float64{{0.1, 0.2}}

	cases := []struct {
		method string
		want   []string
	}{
		{AuxMethodBM25, []string{"text"}},
		{AuxMethodBMSparse, []string{"text", "sparse", "rrf"}},
		{AuxMethodBM25MultiVector, []string{"text", "match_tensor"}},
		{AuxMethodBMSparseMultiVector, []string{"text", "sparse", "rrf", "match_tensor"}},
		{AuxMethodSparse, []string{"sparse"}},
		{AuxMethodSparseMultiVector, []string{"sparse", "match_tensor"}},
		{AuxMethodDenseBM25, []string{"text", "dense", "rrf"}},
		{AuxMethodDenseBM25MultiVector, []string{"text", "dense", "rrf", "match_tensor"}},
		{AuxMethodDenseBMSparseMultiVector, []string{"text", "sparse", "dense", "rrf", "match_tensor"}},
	}
	for _, tc := range cases {
		plan, err := ResolveAuxSearchPlan(tc.method)
		if err != nil {
			t.Fatalf("ResolveAuxSearchPlan(%q): %v", tc.method, err)
		}
		exprs := assembleAuxMatchExprs(plan, matchText, sparseExpr, denseExpr, queryTensor, 32)
		var got []string
		for _, e := range exprs {
			switch v := e.(type) {
			case string:
				if v == "MATCH TEXT" {
					got = append(got, "text")
				} else {
					got = append(got, "dense")
				}
			case *types.MatchSparseExpr:
				got = append(got, "sparse")
			case *types.FusionExpr:
				got = append(got, v.Method)
				if v.Method == "match_tensor" && v.FusionParams["k_candidates"] != 32 {
					t.Errorf("%s: k_candidates = %v, want 32", tc.method, v.FusionParams["k_candidates"])
				}
			default:
				t.Errorf("%s: unexpected expr type %T", tc.method, e)
			}
		}
		if fmt.Sprint(got) != fmt.Sprint(tc.want) {
			t.Errorf("%s: exprs = %v, want %v", tc.method, got, tc.want)
		}
	}
}
