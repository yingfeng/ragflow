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
	"context"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"ragflow/internal/common"
	"ragflow/internal/engine/types"
	"ragflow/internal/entity/models"
	"ragflow/internal/server/config"

	infinitysdk "github.com/infiniflow/infinity-go-sdk"
)

// TestAuxEmbeddingInfinityLive runs a real end-to-end check against a local
// Rust Infinity Thrift server (built from the workspace with TypeOptions and
// match_tensor support) and the two llama.cpp sidecars.
//
// Required env:
//
//	RAGFLOW_AUX_INFINITY_URI     e.g. 127.0.0.1:23897
//	RAGFLOW_AUX_SPARSE_URL       e.g. http://127.0.0.1:18081
//	RAGFLOW_AUX_MULTI_URL        e.g. http://127.0.0.1:18082
func TestAuxEmbeddingInfinityLive(t *testing.T) {
	uri := os.Getenv("RAGFLOW_AUX_INFINITY_URI")
	sparseURL := os.Getenv("RAGFLOW_AUX_SPARSE_URL")
	multiURL := os.Getenv("RAGFLOW_AUX_MULTI_URL")
	if uri == "" || sparseURL == "" || multiURL == "" {
		t.Skip("set RAGFLOW_AUX_INFINITY_URI, RAGFLOW_AUX_SPARSE_URL and RAGFLOW_AUX_MULTI_URL to run live Infinity aux embedding e2e test")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()

	sparseName := "linkup-racine-sparse"
	multiName := "linkup-racine-late"
	sDriver := models.NewOpenAIAPICompatibleModel(map[string]string{"default": sparseURL}, models.URLSuffix{Embedding: "/v1/embeddings"})
	sModel := models.NewEmbeddingModel(sDriver, &sparseName, &models.APIConfig{BaseURL: &sparseURL}, 0)
	mDriver := models.NewOpenAIAPICompatibleModel(map[string]string{"default": multiURL}, models.URLSuffix{Embedding: "/v1/embeddings"})
	mModel := models.NewEmbeddingModel(mDriver, &multiName, &models.APIConfig{BaseURL: &multiURL}, 0)

	encodeDoc := func(text string) (map[string]any, [][]float64) {
		t.Helper()
		sOut, err := sModel.ModelDriver.Embed(ctx, &sparseName, models.EmbedRequest{Texts: []string{text}}, sModel.APIConfig, nil, nil)
		if err != nil || len(sOut) == 0 || sOut[0].Sparse == nil {
			t.Fatalf("sparse doc encode failed: out=%v err=%v", sOut, err)
		}
		mOut, err := mModel.ModelDriver.Embed(ctx, &multiName, models.EmbedRequest{Texts: []string{text}}, mModel.APIConfig, nil, nil)
		if err != nil || len(mOut) == 0 || len(mOut[0].TokenEmbeddings) == 0 {
			t.Fatalf("multi doc encode failed: err=%v", err)
		}
		sv := map[string]any{
			"indices": sOut[0].Sparse.Indices,
			"values":  sOut[0].Sparse.Values,
		}
		return sv, mOut[0].TokenEmbeddings
	}
	encodeQuery := func(text string) (*types.MatchSparseExpr, [][]float64) {
		t.Helper()
		sOut, err := sModel.ModelDriver.Embed(ctx, &sparseName, models.EmbedRequest{Texts: []string{text}, Query: true}, sModel.APIConfig, nil, nil)
		if err != nil || len(sOut) == 0 || sOut[0].Sparse == nil {
			t.Fatalf("sparse query encode failed: err=%v", err)
		}
		mOut, err := mModel.ModelDriver.Embed(ctx, &multiName, models.EmbedRequest{Texts: []string{text}, Query: true}, mModel.APIConfig, nil, nil)
		if err != nil || len(mOut) == 0 || len(mOut[0].TokenEmbeddings) == 0 {
			t.Fatalf("multi query encode failed: err=%v", err)
		}
		sv, ok := common.NormalizeSparseVector(sOut[0].Sparse.Indices, sOut[0].Sparse.Values)
		if !ok {
			t.Fatal("empty normalized sparse query vector")
		}
		return &types.MatchSparseExpr{
			VectorColumnName: common.SparseVectorColumnName,
			Indices:          sv.Indices,
			Values:           sv.Values,
			DistanceType:     "ip",
			TopN:             20,
		}, mOut[0].TokenEmbeddings
	}

	eng, err := NewEngine(ctx, config.InfinityConfig{
		URI:             uri,
		DBName:          "aux_e2e_db",
		MappingFileName: "infinity_mapping.json",
	})
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()

	baseName := "ragflow_aux_e2e"
	kbID := "kbsparsemulti"
	defer func() {
		if err := eng.DropChunkStore(context.Background(), baseName, kbID); err != nil {
			t.Logf("cleanup DropChunkStore: %v", err)
		}
	}()

	docs := []string{
		"quantum computing error correction codes surface codes stabilizer measurements",
		"photosynthesis chlorophyll light dependent reactions in plant chloroplasts",
		"kubernetes horizontal pod autoscaler cpu utilization deployment scaling",
		"french revolution causes estates general monarchy financial crisis 1789",
		"rust ownership borrow checker lifetimes memory safety without garbage collection",
		"plate tectonics seafloor spreading subduction zones continental drift",
	}
	chunks := make([]map[string]any, 0, len(docs))
	for i, text := range docs {
		sv, mv := encodeDoc(text)
		chunks = append(chunks, map[string]any{
			"id":                          fmt.Sprintf("chunk-%d", i),
			"kb_id":                       kbID,
			"doc_id":                      fmt.Sprintf("doc-%d", i),
			"docnm_kwd":                   fmt.Sprintf("doc-%d", i),
			"content_with_weight":         text,
			"available_int":               1,
			common.SparseVectorColumnName: sv,
			common.MultiVectorColumnName:  mv,
		})
	}

	// 1. Insert without any dense vector column: table is auto-created with
	// vecSize == 0, then q_sparse and q_multivector are added via AddColumns.
	if _, err := eng.InsertChunks(ctx, chunks, baseName, kbID, "English"); err != nil {
		t.Fatalf("InsertChunks (aux-only table) failed: %v", err)
	}

	// Verify DDL: column types carry SCALAR_U8 compression on q_multivector and
	// sparse type on q_sparse, BMP index exists, and no index on q_multivector.
	db, release, err := eng.client.checkoutDatabase(ctx, "aux_e2e_test")
	if err != nil {
		t.Fatalf("checkoutDatabase: %v", err)
	}
	tableName := buildChunkTableName(baseName, kbID)
	tbl, err := db.GetTable(tableName)
	if err != nil {
		release()
		t.Fatalf("GetTable(%s): %v", tableName, err)
	}
	colsResp, err := tbl.ShowColumns()
	if err != nil {
		release()
		t.Fatalf("ShowColumns: %v", err)
	}
	qr, ok := colsResp.(*infinitysdk.QueryResult)
	if !ok {
		release()
		t.Fatalf("unexpected ShowColumns type %T", colsResp)
	}
	sawSparse, sawMultiU8 := false, false
	nameArr, typeArr := qr.Data["name"], qr.Data["type"]
	for i := range nameArr {
		name, _ := nameArr[i].(string)
		typ, _ := typeArr[i].(string)
		t.Logf("column: %s -> %s", name, typ)
		if name == common.SparseVectorColumnName {
			sawSparse = true
			if !strings.Contains(strings.ToUpper(typ), "SPARSE") {
				t.Errorf("q_sparse type is not SPARSE: %s", typ)
			}
		}
		if name == common.MultiVectorColumnName {
			sawMultiU8 = strings.Contains(strings.ToUpper(typ), "SCALAR_U8")
		}
	}
	// BMP index must exist on q_sparse and no ANN index on q_multivector.
	if _, err := tbl.ShowIndex(sparseBMPIndexName); err != nil {
		t.Errorf("expected BMP index %s on q_sparse: %v", sparseBMPIndexName, err)
	} else {
		t.Logf("BMP index %s verified via ShowIndex", sparseBMPIndexName)
	}
	if idxResp, err := tbl.ListIndexes(); err == nil {
		if lqr, ok := idxResp.(*infinitysdk.QueryResult); ok {
			for k, col := range lqr.Data {
				t.Logf("index list column %s: %v", k, col)
			}
			if cnames, ok := lqr.Data["column_name"]; ok {
				for _, c := range cnames {
					if s, _ := c.(string); s == common.MultiVectorColumnName {
						t.Errorf("unexpected index on multivector column q_multivector (should be rerank-only, no ANN/BMP index)")
					}
				}
			}
		}
	} else {
		t.Logf("ListIndexes note: %v", err)
	}
	release()
	if !sawSparse {
		t.Error("q_sparse column missing from table")
	}
	if !sawMultiU8 {
		t.Errorf("q_multivector does not report SCALAR_U8 compressed storage")
	}

	tensorFusion := func(qTensor [][]float64, k, topN int) *types.FusionExpr {
		if topN < k {
			topN = k
		}
		return &types.FusionExpr{
			Method: "match_tensor",
			TopN:   topN,
			FusionParams: map[string]interface{}{
				"field":         common.MultiVectorColumnName,
				"query_tensor":  qTensor,
				"budget_rerank": true,
				"k_candidates":  k,
				"alpha":         0,
				"beta":          0,
			},
		}
	}

	// 2. BM25 + Sparse + RRF + MaxSim late-interaction rerank.
	qSparse, qMulti := encodeQuery("how do quantum computers correct errors?")
	res, err := eng.Search(ctx, &types.SearchRequest{
		IndexNames:         []string{baseName},
		KbIDs:              []string{kbID},
		Limit:              3,
		IncludeUnavailable: true,
		SelectFields:       []string{"id", "content_with_weight", "_score"},
		MatchExprs: []interface{}{
			&types.MatchTextExpr{
				Fields:       []string{"content_ltks"},
				MatchingText: "quantum computers correct errors",
				TopN:         20,
			},
			qSparse,
			&types.FusionExpr{Method: "rrf", TopN: 20, FusionParams: map[string]interface{}{}},
			tensorFusion(qMulti, 10, 10),
		},
	})
	if err != nil {
		t.Fatalf("hybrid BM25+sparse+tensor search failed: %v", err)
	}
	if len(res.Chunks) == 0 {
		t.Fatal("hybrid BM25+sparse+tensor search returned 0 chunks")
	}
	topID, _ := res.Chunks[0]["id"].(string)
	topScore := 0.0
	if s, ok := res.Chunks[0]["_score"].(float64); ok {
		topScore = s
	}
	t.Logf("hybrid top hit: id=%s score=%.4f content=%v", topID, topScore, res.Chunks[0]["content_with_weight"])
	if topID != "chunk-0" {
		t.Errorf("expected quantum doc chunk-0 as top hit, got %s (all: %+v)", topID, res.Chunks)
	}
	if topScore == 0 {
		t.Errorf("expected non-zero MaxSim _score from score() projection, got 0 (chunk: %+v)", res.Chunks[0])
	}

	// 3. Pure sparse + match_tensor rerank (no text match, no fusion for sparse;
	// single sparse match followed by match_tensor).
	resSparse, err := eng.Search(ctx, &types.SearchRequest{
		IndexNames:         []string{baseName},
		KbIDs:              []string{kbID},
		Limit:              3,
		IncludeUnavailable: true,
		SelectFields:       []string{"id", "content_with_weight", "_score"},
		MatchExprs: []interface{}{
			qSparse,
			tensorFusion(qMulti, 10, 10),
		},
	})
	if err != nil {
		t.Fatalf("sparse-only + tensor search failed: %v", err)
	}
	if len(resSparse.Chunks) == 0 {
		t.Fatal("sparse-only + tensor search returned 0 chunks")
	}
	t.Logf("sparse+tensor top hit: id=%v _score=%v", resSparse.Chunks[0]["id"], resSparse.Chunks[0]["_score"])

	// 4. Pure sparse without any fusion: score() legality on bare MATCH SPARSE.
	resBare, err := eng.Search(ctx, &types.SearchRequest{
		IndexNames:         []string{baseName},
		KbIDs:              []string{kbID},
		Limit:              3,
		IncludeUnavailable: true,
		SelectFields:       []string{"id", "content_with_weight", "_score"},
		MatchExprs: []interface{}{
			qSparse,
		},
	})
	if err != nil {
		t.Errorf("bare sparse-only search failed (score() on MATCH SPARSE): %v", err)
	} else {
		t.Logf("bare sparse top hit: id=%v _score=%v", resBare.Chunks[0]["id"], resBare.Chunks[0]["_score"])
	}

	// 5. Table with a dense vector column alongside q_sparse and q_multivector.
	kbDense := "kbdenseaux"
	defer func() {
		if err := eng.DropChunkStore(context.Background(), baseName, kbDense); err != nil {
			t.Logf("cleanup DropChunkStore dense: %v", err)
		}
	}()
	denseVec := make([]float64, 16)
	denseVec[0] = 1
	denseChunks := make([]map[string]any, len(chunks))
	for i, c := range chunks {
		cp := make(map[string]any, len(c)+1)
		for k, v := range c {
			cp[k] = v
		}
		cp["id"] = fmt.Sprintf("dense-chunk-%d", i)
		cp["kb_id"] = kbDense
		cp[common.VectorColumnName(len(denseVec))] = denseVec
		denseChunks[i] = cp
	}
	if _, err := eng.InsertChunks(ctx, denseChunks, baseName, kbDense, "English"); err != nil {
		t.Fatalf("InsertChunks (dense + aux table) failed: %v", err)
	}
	resHybridDense, err := eng.Search(ctx, &types.SearchRequest{
		IndexNames:         []string{baseName},
		KbIDs:              []string{kbDense},
		Limit:              3,
		IncludeUnavailable: true,
		SelectFields:       []string{"id", "content_with_weight", "_score"},
		MatchExprs: []interface{}{
			&types.MatchTextExpr{
				Fields:       []string{"content_ltks"},
				MatchingText: "quantum computers correct errors",
				TopN:         20,
			},
			qSparse,
			&types.FusionExpr{Method: "rrf", TopN: 20, FusionParams: map[string]interface{}{}},
			tensorFusion(qMulti, 10, 10),
		},
	})
	if err != nil {
		t.Fatalf("dense-aux table search failed: %v", err)
	}
	if len(resHybridDense.Chunks) == 0 || resHybridDense.Chunks[0]["id"] != "dense-chunk-0" {
		t.Errorf("expected dense-chunk-0 top hit on dense+aux table, got %+v", resHybridDense.Chunks)
	}
	_ = resSparse
}
