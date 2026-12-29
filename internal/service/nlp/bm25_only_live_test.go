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

	infengine "ragflow/internal/engine/infinity"
	"ragflow/internal/server/config"
	"ragflow/internal/service/nlp"
	"ragflow/internal/tokenizer"
)

// TestBM25OnlyInfinityLive proves a dataset with zero embedding models can
// create its Infinity table (vectorSize == 0, no dense column), insert chunks,
// and retrieve them via BM25 with EmbeddingModel == nil (no embedding service).
func TestBM25OnlyInfinityLive(t *testing.T) {
	uri := os.Getenv("RAGFLOW_AUX_INFINITY_URI")
	if uri == "" {
		t.Skip("set RAGFLOW_AUX_INFINITY_URI to run live pure-BM25 test")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	eng, err := infengine.NewEngine(ctx, config.InfinityConfig{
		URI:             uri,
		DBName:          "bm25_only_e2e_db",
		MappingFileName: "infinity_mapping.json",
	})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	defer eng.Close()

	tenantID := "bm25only"
	baseName := "ragflow_" + tenantID
	kbID := "kbbm25only01"
	defer func() {
		if err := eng.DropChunkStore(context.Background(), baseName, kbID); err != nil {
			t.Logf("cleanup DropChunkStore: %v", err)
		}
	}()

	if err := tokenizer.Init(nil); err != nil {
		t.Fatalf("tokenizer.Init: %v", err)
	}
	tok := tokenizer.New("English")

	texts := []string{
		"quantum computing error correction codes surface codes stabilizer measurements",
		"photosynthesis chlorophyll light dependent reactions in plant chloroplasts",
		"kubernetes horizontal pod autoscaler cpu utilization deployment scaling",
	}
	chunks := make([]map[string]any, 0, len(texts))
	for i, txt := range texts {
		ltks, err := tok.Tokenize(txt)
		if err != nil {
			t.Fatalf("tokenize: %v", err)
		}
		smLtks, err := tok.FineGrainedTokenize(ltks)
		if err != nil {
			t.Fatalf("fine-grain tokenize: %v", err)
		}
		// Deliberately NO q_<dim>_vec, q_sparse, or q_multivector fields.
		chunks = append(chunks, map[string]any{
			"id":                  fmt.Sprintf("bm25-chunk-%d", i),
			"kb_id":               kbID,
			"doc_id":              fmt.Sprintf("bm25-doc-%d", i),
			"docnm_kwd":           fmt.Sprintf("doc-%d", i),
			"content_with_weight": txt,
			"content_ltks":        ltks,
			"content_sm_ltks":     smLtks,
			"available_int":       1,
		})
	}
	// Table does not exist yet -> InsertChunks auto-creates it with vectorSize == 0.
	if _, err := eng.InsertChunks(ctx, chunks, baseName, kbID, "English"); err != nil {
		t.Fatalf("InsertChunks (pure BM25, vectorSize=0): %v", err)
	}

	if nlp.GetQueryBuilder() == nil {
		if err := nlp.InitQueryBuilder(""); err != nil {
			t.Fatalf("InitQueryBuilder: %v", err)
		}
	}
	svc := nlp.NewRetrievalService(eng, nil)
	out, err := svc.Search(ctx, &nlp.RetrievalSearchRequest{
		Question:        "quantum error correction",
		TenantIDs:       []string{tenantID},
		KbIDs:           []string{kbID},
		Page:            1,
		PageSize:        3,
		EmbeddingModel:  nil, // pure BM25: no dense embedding model
		AuxSearchMethod: nlp.AuxMethodAuto,
		Language:        "English",
	})
	if err != nil {
		t.Fatalf("Search pure BM25: %v", err)
	}
	if len(out.IDs) == 0 || out.IDs[0] != "bm25-chunk-0" {
		t.Fatalf("expected bm25-chunk-0 top hit, got total=%d ids=%v", out.Total, out.IDs)
	}
	t.Logf("pure BM25 live search hit total=%d top=%s", out.Total, out.IDs[0])
}
