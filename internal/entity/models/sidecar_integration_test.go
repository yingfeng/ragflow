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

package models

import (
	"context"
	"os"
	"testing"
	"time"
)

func TestSidecarOpenAICompatibleLive(t *testing.T) {
	sparseURL := os.Getenv("RAGFLOW_AUX_SPARSE_URL")
	multiURL := os.Getenv("RAGFLOW_AUX_MULTI_URL")
	if sparseURL == "" || multiURL == "" {
		t.Skip("set RAGFLOW_AUX_SPARSE_URL and RAGFLOW_AUX_MULTI_URL to run live sidecar test")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// Sparse sidecar via OpenAI-API-Compatible (which embeds VllmModel).
	sparseName := "linkup-racine-sparse"
	sparseDriver := NewOpenAIAPICompatibleModel(map[string]string{"default": sparseURL}, URLSuffix{Embedding: "/v1/embeddings"})
	smodel := NewEmbeddingModel(sparseDriver, &sparseName, &APIConfig{BaseURL: &sparseURL}, 0)
	sdoc, err := smodel.ModelDriver.Embed(ctx, &sparseName, EmbedRequest{Texts: []string{"quantum computing error correction codes"}}, smodel.APIConfig, nil, nil)
	if err != nil {
		t.Fatalf("sparse doc embed failed: %v", err)
	}
	if len(sdoc) != 1 || sdoc[0].Sparse == nil || len(sdoc[0].Sparse.Indices) == 0 {
		t.Fatalf("sparse response missing sparse payload: %+v", sdoc)
	}
	squery, err := smodel.ModelDriver.Embed(ctx, &sparseName, EmbedRequest{Texts: []string{"quantum error correction"}, Query: true}, smodel.APIConfig, nil, nil)
	if err != nil {
		t.Fatalf("sparse query embed failed: %v", err)
	}
	if squery[0].Sparse == nil || len(squery[0].Sparse.Indices) == 0 {
		t.Fatal("sparse query response missing sparse payload")
	}
	t.Logf("sparse: doc nnz=%d query nnz=%d", len(sdoc[0].Sparse.Indices), len(squery[0].Sparse.Indices))

	// Multivector sidecar.
	multiName := "linkup-racine-late"
	multiDriver := NewOpenAIAPICompatibleModel(map[string]string{"default": multiURL}, URLSuffix{Embedding: "/v1/embeddings"})
	mmodel := NewEmbeddingModel(multiDriver, &multiName, &APIConfig{BaseURL: &multiURL}, 0)
	mdoc, err := mmodel.ModelDriver.Embed(ctx, &multiName, EmbedRequest{Texts: []string{"quantum computing error correction codes"}}, mmodel.APIConfig, nil, nil)
	if err != nil {
		t.Fatalf("multi doc embed failed: %v", err)
	}
	if len(mdoc) != 1 || len(mdoc[0].TokenEmbeddings) == 0 || len(mdoc[0].TokenEmbeddings[0]) != 64 {
		t.Fatalf("multi response missing token_embeddings of width 64: %+v", mdoc[0])
	}
	mquery, err := mmodel.ModelDriver.Embed(ctx, &multiName, EmbedRequest{Texts: []string{"quantum error correction"}, Query: true}, mmodel.APIConfig, nil, nil)
	if err != nil {
		t.Fatalf("multi query embed failed: %v", err)
	}
	if len(mquery[0].TokenEmbeddings) == 0 || len(mquery[0].TokenEmbeddings[0]) != 64 {
		t.Fatal("multi query response missing token_embeddings of width 64")
	}
	t.Logf("multivector: doc tokens=%d query tokens=%d", len(mdoc[0].TokenEmbeddings), len(mquery[0].TokenEmbeddings))
}
