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

//go:build desktop && cgo

package desktop

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"ragflow/internal/common"
	infengine "ragflow/internal/engine/infinity"
	"ragflow/internal/engine/types"
	"ragflow/internal/entity/models"
	"ragflow/internal/server/config"
)

// TestEmbeddedInfinityAuxEmbeddingLive verifies that the linked
// libinfinity_embedded.a supports the sparse/multivector columns and
// match_tensor fusion over the embedded Thrift endpoint.
func TestEmbeddedInfinityAuxEmbeddingLive(t *testing.T) {
	if os.Getenv("RAGFLOW_DESKTOP_AUX_E2E") != "1" {
		t.Skip("set RAGFLOW_DESKTOP_AUX_E2E=1 to run embedded Infinity aux embedding test")
	}
	sparseURL := os.Getenv("RAGFLOW_AUX_SPARSE_URL")
	multiURL := os.Getenv("RAGFLOW_AUX_MULTI_URL")
	if sparseURL == "" || multiURL == "" {
		t.Skip("set RAGFLOW_AUX_SPARSE_URL and RAGFLOW_AUX_MULTI_URL for sidecar encoding")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()

	if os.Getenv("INFINITY_RESOURCE_PATH") == "" {
		_ = os.Setenv("INFINITY_RESOURCE_PATH", "/usr/share/infinity/resource")
	}
	emb, err := startEmbeddedInfinity(t.TempDir())
	if err != nil {
		t.Fatalf("startEmbeddedInfinity: %v", err)
	}
	defer emb.Close()
	t.Logf("embedded Infinity serving on %s", emb.Addr())

	eng, err := infengine.NewEngine(ctx, config.InfinityConfig{
		URI:             emb.Addr(),
		DBName:          "embedded_aux_db",
		MappingFileName: "infinity_mapping.json",
	})
	if err != nil {
		t.Fatalf("NewEngine embedded: %v", err)
	}
	defer eng.Close()

	sparseName := "linkup-racine-sparse"
	multiName := "linkup-racine-late"
	sDriver := models.NewOpenAIAPICompatibleModel(map[string]string{"default": sparseURL}, models.URLSuffix{Embedding: "/v1/embeddings"})
	sModel := models.NewEmbeddingModel(sDriver, &sparseName, &models.APIConfig{BaseURL: &sparseURL}, 0)
	mDriver := models.NewOpenAIAPICompatibleModel(map[string]string{"default": multiURL}, models.URLSuffix{Embedding: "/v1/embeddings"})
	mModel := models.NewEmbeddingModel(mDriver, &multiName, &models.APIConfig{BaseURL: &multiURL}, 0)

	texts := []string{
		"quantum computing error correction codes surface codes stabilizer measurements",
		"photosynthesis chlorophyll light dependent reactions in plant chloroplasts",
		"kubernetes horizontal pod autoscaler cpu utilization deployment scaling",
	}
	chunks := make([]map[string]any, 0, len(texts))
	for i, txt := range texts {
		sOut, err := sModel.ModelDriver.Embed(ctx, &sparseName, models.EmbedRequest{Texts: []string{txt}}, sModel.APIConfig, nil, nil)
		if err != nil || len(sOut) == 0 || sOut[0].Sparse == nil {
			t.Fatalf("sparse doc embed: %v", err)
		}
		mOut, err := mModel.ModelDriver.Embed(ctx, &multiName, models.EmbedRequest{Texts: []string{txt}}, mModel.APIConfig, nil, nil)
		if err != nil || len(mOut) == 0 || len(mOut[0].TokenEmbeddings) == 0 {
			t.Fatalf("multi doc embed: %v", err)
		}
		chunks = append(chunks, map[string]any{
			"id":                          fmt.Sprintf("emb-chunk-%d", i),
			"kb_id":                       "embkb",
			"doc_id":                      fmt.Sprintf("emb-doc-%d", i),
			"content_with_weight":         txt,
			"available_int":               1,
			common.SparseVectorColumnName: map[string]any{"indices": sOut[0].Sparse.Indices, "values": sOut[0].Sparse.Values},
			common.MultiVectorColumnName:  mOut[0].TokenEmbeddings,
		})
	}
	if _, err := eng.InsertChunks(ctx, chunks, "ragflow_embedded_aux", "embkb", "English"); err != nil {
		t.Fatalf("embedded InsertChunks: %v", err)
	}

	sq, err := sModel.ModelDriver.Embed(ctx, &sparseName, models.EmbedRequest{Texts: []string{"quantum error correction"}, Query: true}, sModel.APIConfig, nil, nil)
	if err != nil || len(sq) == 0 || sq[0].Sparse == nil {
		t.Fatalf("sparse query embed: %v", err)
	}
	mq, err := mModel.ModelDriver.Embed(ctx, &multiName, models.EmbedRequest{Texts: []string{"quantum error correction"}, Query: true}, mModel.APIConfig, nil, nil)
	if err != nil || len(mq) == 0 || len(mq[0].TokenEmbeddings) == 0 {
		t.Fatalf("multi query embed: %v", err)
	}
	sv, _ := common.NormalizeSparseVector(sq[0].Sparse.Indices, sq[0].Sparse.Values)

	res, err := eng.Search(ctx, &types.SearchRequest{
		IndexNames:         []string{"ragflow_embedded_aux"},
		KbIDs:              []string{"embkb"},
		Limit:              2,
		IncludeUnavailable: true,
		SelectFields:       []string{"id", "content_with_weight", "_score"},
		MatchExprs: []interface{}{
			&types.MatchSparseExpr{
				VectorColumnName: common.SparseVectorColumnName,
				Indices:          sv.Indices,
				Values:           sv.Values,
				DistanceType:     "ip",
				TopN:             10,
			},
			&types.FusionExpr{
				Method: "match_tensor",
				TopN:   10,
				FusionParams: map[string]interface{}{
					"field":         common.MultiVectorColumnName,
					"query_tensor":  mq[0].TokenEmbeddings,
					"budget_rerank": true,
					"k_candidates":  10,
					"alpha":         0,
					"beta":          0,
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("embedded Search: %v", err)
	}
	if len(res.Chunks) == 0 || res.Chunks[0]["id"] != "emb-chunk-0" {
		t.Fatalf("expected emb-chunk-0 top hit from embedded engine, got %+v", res.Chunks)
	}
	t.Logf("embedded top hit id=%v _score=%v", res.Chunks[0]["id"], res.Chunks[0]["_score"])
}
