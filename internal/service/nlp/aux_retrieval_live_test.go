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

package nlp_test

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"ragflow/internal/common"
	infengine "ragflow/internal/engine/infinity"
	"ragflow/internal/entity/models"
	"ragflow/internal/server/config"
	"ragflow/internal/service/nlp"
)

// TestAuxRetrievalNLPLive exercises RetrievalService.Search with real
// sidecar-backed sparse and multivector query models against a live Infinity.
func TestAuxRetrievalNLPLive(t *testing.T) {
	uri := os.Getenv("RAGFLOW_AUX_INFINITY_URI")
	sparseURL := os.Getenv("RAGFLOW_AUX_SPARSE_URL")
	multiURL := os.Getenv("RAGFLOW_AUX_MULTI_URL")
	if uri == "" || sparseURL == "" || multiURL == "" {
		t.Skip("set RAGFLOW_AUX_INFINITY_URI, RAGFLOW_AUX_SPARSE_URL and RAGFLOW_AUX_MULTI_URL to run live nlp aux retrieval test")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()

	sparseName := "linkup-racine-sparse"
	multiName := "linkup-racine-late"
	sDriver := models.NewOpenAIAPICompatibleModel(map[string]string{"default": sparseURL}, models.URLSuffix{Embedding: "/v1/embeddings"})
	sModel := models.NewEmbeddingModel(sDriver, &sparseName, &models.APIConfig{BaseURL: &sparseURL}, 0)
	mDriver := models.NewOpenAIAPICompatibleModel(map[string]string{"default": multiURL}, models.URLSuffix{Embedding: "/v1/embeddings"})
	mModel := models.NewEmbeddingModel(mDriver, &multiName, &models.APIConfig{BaseURL: &multiURL}, 0)

	eng, err := infengine.NewEngine(ctx, config.InfinityConfig{
		URI:             uri,
		DBName:          "aux_nlp_e2e_db",
		MappingFileName: "infinity_mapping.json",
	})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	defer eng.Close()

	tenantID := "auxn"
	baseName := "ragflow_" + tenantID
	kbID := "kbnlpaux"
	defer func() {
		if err := eng.DropChunkStore(context.Background(), baseName, kbID); err != nil {
			t.Logf("cleanup DropChunkStore: %v", err)
		}
	}()

	texts := []string{
		"quantum computing error correction codes surface codes stabilizer measurements",
		"photosynthesis chlorophyll light dependent reactions in plant chloroplasts",
		"kubernetes horizontal pod autoscaler cpu utilization deployment scaling",
		"french revolution causes estates general monarchy financial crisis 1789",
		"plate tectonics seafloor spreading subduction zones continental drift",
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
			"id":                          fmt.Sprintf("nlp-chunk-%d", i),
			"kb_id":                       kbID,
			"doc_id":                      fmt.Sprintf("nlp-doc-%d", i),
			"docnm_kwd":                   fmt.Sprintf("doc-%d", i),
			"content_with_weight":         txt,
			"available_int":               1,
			common.SparseVectorColumnName: map[string]any{"indices": sOut[0].Sparse.Indices, "values": sOut[0].Sparse.Values},
			common.MultiVectorColumnName:  mOut[0].TokenEmbeddings,
		})
	}
	if _, err := eng.InsertChunks(ctx, chunks, baseName, kbID, "English"); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	if nlp.GetQueryBuilder() == nil {
		if err := nlp.InitQueryBuilder(""); err != nil {
			t.Fatalf("InitQueryBuilder: %v", err)
		}
	}
	svc := nlp.NewRetrievalService(eng, nil)
	out, err := svc.Search(ctx, &nlp.RetrievalSearchRequest{
		Question:                  "how do quantum computers correct errors?",
		TenantIDs:                 []string{tenantID},
		KbIDs:                     []string{kbID},
		Page:                      1,
		PageSize:                  3,
		SparseEmbeddingModel:      sModel,
		MultiVectorEmbeddingModel: mModel,
		AuxCandidatePool:          10,
		Language:                  "English",
	})
	if err != nil {
		t.Fatalf("nlp Search (sparse + multivector) failed: %v", err)
	}
	if len(out.Chunks) == 0 {
		t.Fatal("nlp Search returned 0 chunks")
	}
	topID := out.IDs[0]
	t.Logf("nlp top ids=%v", out.IDs)
	if topID != "nlp-chunk-0" {
		t.Errorf("expected nlp-chunk-0 as top hit, got %s (all ids: %v)", topID, out.IDs)
	}
	if fm, ok := out.Field[topID]; ok {
		t.Logf("top field _score=%v", fm["_score"])
		if s, ok := fm["_score"].(float64); !ok || s <= 0 {
			t.Errorf("expected positive MaxSim _score in Field, got %#v", fm["_score"])
		}
	} else {
		t.Errorf("top ID %s missing from Field map (keys: %d)", topID, len(out.Field))
	}

	// Sparse-only configured dataset (no multivector model): still works.
	outSparseOnly, err := svc.Search(ctx, &nlp.RetrievalSearchRequest{
		Question:             "photosynthesis chlorophyll reactions",
		TenantIDs:            []string{tenantID},
		KbIDs:                []string{kbID},
		Page:                 1,
		PageSize:             3,
		SparseEmbeddingModel: sModel,
		AuxCandidatePool:     10,
		Language:             "English",
	})
	if err != nil {
		t.Fatalf("nlp Search (sparse-only) failed: %v", err)
	}
	if len(outSparseOnly.IDs) == 0 || outSparseOnly.IDs[0] != "nlp-chunk-1" {
		t.Errorf("expected nlp-chunk-1 for photosynthesis query, got %v", outSparseOnly.IDs)
	}

	// All named auxiliary search methods must produce valid Infinity queries
	// and rank the quantum chunk first for the quantum question.
	for _, method := range []string{
		nlp.AuxMethodBM25,
		nlp.AuxMethodBMSparse,
		nlp.AuxMethodBM25MultiVector,
		nlp.AuxMethodBMSparseMultiVector,
		nlp.AuxMethodSparse,
		nlp.AuxMethodSparseMultiVector,
	} {
		res, searchErr := svc.Search(ctx, &nlp.RetrievalSearchRequest{
			Question:                  "how do quantum computers correct errors?",
			TenantIDs:                 []string{tenantID},
			KbIDs:                     []string{kbID},
			Page:                      1,
			PageSize:                  3,
			SparseEmbeddingModel:      sModel,
			MultiVectorEmbeddingModel: mModel,
			AuxCandidatePool:          10,
			AuxSearchMethod:           method,
			Language:                  "English",
		})
		if searchErr != nil {
			t.Errorf("nlp Search method=%s failed: %v", method, searchErr)
			continue
		}
		if len(res.IDs) == 0 || res.IDs[0] != "nlp-chunk-0" {
			t.Errorf("method=%s top ids=%v, want nlp-chunk-0 first", method, res.IDs)
		}
		t.Logf("method=%s ids=%v score=%v", method, res.IDs, res.Field[res.IDs[0]]["_score"])
	}
}
