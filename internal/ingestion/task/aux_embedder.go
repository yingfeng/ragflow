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

package task

import (
	"context"
	"errors"
	"fmt"

	"ragflow/internal/common"
	"ragflow/internal/dao"
	"ragflow/internal/engine"
	"ragflow/internal/entity/models"
	componentpkg "ragflow/internal/ingestion/component"
	"ragflow/internal/permission"
	"ragflow/internal/service"
)

// auxEmbedderEngineType is bound by InitEmbedderResolver from the server
// assembly point so this package never calls engine.Get* globals (arch_test.go).
var auxEmbedderEngineType string

// sidecarAuxBatchSize bounds one HTTP /v1/embeddings request to the llama.cpp
// sidecar. The sidecar serializes encoding per context; smaller batches keep
// progress moving and avoid gateway timeouts on long document batches.
const sidecarAuxBatchSize = 8

func sidecarAuxEmbedBatched(ctx context.Context, m *models.EmbeddingModel, texts []string) ([]models.EmbeddingData, error) {
	if m == nil || m.ModelDriver == nil || m.ModelName == nil {
		return nil, errors.New("auxiliary embedding model is not initialized")
	}
	if len(texts) == 0 {
		return []models.EmbeddingData{}, nil
	}
	batchSize := min(m.ResolveBatchSize(), sidecarAuxBatchSize)
	if batchSize <= 0 {
		batchSize = sidecarAuxBatchSize
	}
	out := make([]models.EmbeddingData, 0, len(texts))
	var usage common.ModelUsage
	for start := 0; start < len(texts); start += batchSize {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := min(start+batchSize, len(texts))
		usage.InputTokens, usage.TotalTokens = 0, 0
		// Call ModelDriver.Embed directly: the sidecar tokenizes with Lextok and
		// truncates in its own token space, so cl100k pre-trimming here would only
		// cut valid inputs prematurely.
		embeds, err := m.ModelDriver.Embed(ctx, m.ModelName, models.EmbedRequest{
			Texts: texts[start:end],
			Query: false, // document-side encoding ("[D]" prefix / doc skiplist)
		}, m.APIConfig, nil, &usage)
		if err != nil {
			return nil, err
		}
		for _, emb := range embeds {
			idx := emb.Index
			if idx < 0 || idx >= end-start {
				idx = len(out) % batchSize
			}
			emb.Index = start + idx
			out = append(out, emb)
		}
	}
	return out, nil
}

func init() {
	modelFactory := service.NewModelFactory()
	componentpkg.DefaultAuxEmbedderResolver = func(ctx context.Context, tenantID, kbID string) (componentpkg.AuxEmbedFunc, componentpkg.AuxEmbedFunc, error) {
		if embedderResolverDB == nil {
			// Tests that never ran InitEmbedderResolver have no dataset binding
			// to inspect; auxiliary models are unset rather than a fatal error.
			return nil, nil, nil
		}
		kb, err := dao.NewKnowledgebaseDAO().GetByID(ctx, embedderResolverDB, kbID)
		if err != nil {
			if dao.IsNotFoundErr(err) {
				return nil, nil, nil
			}
			return nil, nil, fmt.Errorf("load knowledgebase %s: %w", kbID, err)
		}
		if kb == nil {
			return nil, nil, nil
		}
		hasSparse := kb.SparseEmbdID != nil && *kb.SparseEmbdID != ""
		hasMulti := kb.MultiVectorEmbdID != nil && *kb.MultiVectorEmbdID != ""
		if !hasSparse && !hasMulti {
			return nil, nil, nil
		}
		if auxEmbedderEngineType != string(engine.EngineInfinity) {
			return nil, nil, fmt.Errorf("sparse/multivector embedding is only supported on Infinity (DOC_ENGINE=%s, kb_id=%s)", auxEmbedderEngineType, kbID)
		}
		modelCtx := permission.WithTenantID(ctx, tenantID)
		var sparseFn, multiFn componentpkg.AuxEmbedFunc
		if hasSparse {
			sm, err := modelFactory.NewAuxEmbeddingModel(modelCtx, *kb.SparseEmbdID)
			if err != nil {
				return nil, nil, fmt.Errorf("resolve sparse embedding model %q: %w", *kb.SparseEmbdID, err)
			}
			sparseFn = func(ctx context.Context, texts []string) ([]models.EmbeddingData, error) {
				return sidecarAuxEmbedBatched(ctx, sm, texts)
			}
		}
		if hasMulti {
			mm, err := modelFactory.NewAuxEmbeddingModel(modelCtx, *kb.MultiVectorEmbdID)
			if err != nil {
				return nil, nil, fmt.Errorf("resolve multivector embedding model %q: %w", *kb.MultiVectorEmbdID, err)
			}
			multiFn = func(ctx context.Context, texts []string) ([]models.EmbeddingData, error) {
				return sidecarAuxEmbedBatched(ctx, mm, texts)
			}
		}
		return sparseFn, multiFn, nil
	}
}
