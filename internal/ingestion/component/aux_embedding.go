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
	"fmt"
	"strings"

	"ragflow/internal/common"
	"ragflow/internal/entity/models"
	"ragflow/internal/ingestion/component/schema"
)

// AuxEmbedFunc encodes document-side texts into sparse vectors or per-token
// multi-vectors via an OpenAI-compatible sidecar.
type AuxEmbedFunc func(ctx context.Context, texts []string) ([]models.EmbeddingData, error)

// AuxEmbedderResolver resolves a dataset's optional sparse and multivector
// models from kb_id (never from DSL parameters). Either return value may be nil
// when the dataset has not configured that capability.
type AuxEmbedderResolver func(ctx context.Context, tenantID, kbID string) (sparse AuxEmbedFunc, multi AuxEmbedFunc, err error)

// DefaultAuxEmbedderResolver is wired by internal/ingestion/task (the ingestion
// composition root), mirroring DefaultEmbedderResolver.
var DefaultAuxEmbedderResolver AuxEmbedderResolver

// attachAuxEmbeddings runs dataset-configured sparse / late-interaction models
// on the same text input used for dense embedding and stores them on chunk
// Fields under q_sparse / q_multivector. The Infinity writer converts those
// fields into native SPARSE / MULTIVECTOR column values.
func attachAuxEmbeddings(ctx context.Context, tenantID, kbID string, fields []string, chunks []schema.ChunkDoc, resolver AuxEmbedderResolver) ([]schema.ChunkDoc, error) {
	if resolver == nil || strings.TrimSpace(kbID) == "" || len(chunks) == 0 {
		return chunks, nil
	}
	sparseFn, multiFn, err := resolver(ctx, tenantID, kbID)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: resolve auxiliary embedding models: %w", err)
	}
	if sparseFn == nil && multiFn == nil {
		return chunks, nil
	}

	texts := make([]string, 0, len(chunks))
	rowIndices := make([]int, 0, len(chunks))
	for i := range chunks {
		txt := cleanEmbedText(concatFields(chunks[i], fields))
		if txt == "" {
			continue
		}
		texts = append(texts, txt)
		rowIndices = append(rowIndices, i)
	}
	if len(texts) == 0 {
		return chunks, nil
	}

	if sparseFn != nil {
		results, err := sparseFn(ctx, texts)
		if err != nil {
			return nil, fmt.Errorf("tokenizer: sparse embedding failed: %w", err)
		}
		if len(results) != len(texts) {
			return nil, fmt.Errorf("tokenizer: sparse embedding returned %d vectors for %d inputs", len(results), len(texts))
		}
		for j, data := range results {
			if data.Sparse == nil {
				continue
			}
			sv, ok := common.NormalizeSparseVector(data.Sparse.Indices, data.Sparse.Values)
			if !ok {
				continue
			}
			chunks[rowIndices[j]].SetField(common.SparseVectorColumnName, map[string]any{
				"indices": sv.Indices,
				"values":  sv.Values,
			})
		}
	}

	if multiFn != nil {
		results, err := multiFn(ctx, texts)
		if err != nil {
			return nil, fmt.Errorf("tokenizer: multivector embedding failed: %w", err)
		}
		if len(results) != len(texts) {
			return nil, fmt.Errorf("tokenizer: multivector embedding returned %d vectors for %d inputs", len(results), len(texts))
		}
		for j, data := range results {
			if len(data.TokenEmbeddings) == 0 {
				continue
			}
			chunks[rowIndices[j]].SetField(common.MultiVectorColumnName, data.TokenEmbeddings)
		}
	}
	return chunks, nil
}
