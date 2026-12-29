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

package dataset

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"ragflow/internal/engine"
	"ragflow/internal/entity"
	"ragflow/internal/permission"
	"ragflow/internal/service"
)

var errAuxEmbeddingEngineUnsupported = errors.New("sparse and multivector embedding models are only supported when DOC_ENGINE is infinity")

// checkAuxEmbeddingEngine enforces that sparse / multivector datasets only run
// on Infinity. Elasticsearch, OpenSearch, OceanBase and every other doc engine
// explicitly reject these fields rather than silently dropping the columns.
func checkAuxEmbeddingEngine(docEngine engine.DocEngine) error {
	if docEngine == nil || docEngine.GetType() != string(engine.EngineInfinity) {
		return errAuxEmbeddingEngineUnsupported
	}
	return nil
}

// resolveAuxEmbeddingRef validates that modelRef declares requiredType
// ("sparse" or "multivector") and resolves it to the canonical stored model
// reference. Empty input yields nil (column set to NULL).
func resolveAuxEmbeddingRef(ctx context.Context, mf *service.ModelFactory, rawRef string, requiredType entity.ModelType) (*string, error) {
	rawRef = strings.TrimSpace(rawRef)
	if rawRef == "" {
		return nil, nil
	}
	modelTypes, err := mf.ResolveModelType(ctx, rawRef)
	if err != nil {
		return nil, fmt.Errorf("resolve %s model %q: %w", requiredType.String(), rawRef, err)
	}
	hasType := false
	for _, mt := range modelTypes {
		if mt == requiredType {
			hasType = true
			break
		}
	}
	if !hasType {
		return nil, fmt.Errorf("model %q is not declared with model type %q", rawRef, requiredType.String())
	}
	// Auxiliary models may be declared as ["embedding","sparse"] or as
	// ["sparse"] alone, so do not require the generic embedding bit here;
	// the requiredType check above already enforces the aux capability.
	info, err := mf.ResolveInfo(ctx, 0, rawRef)
	if err != nil {
		return nil, fmt.Errorf("resolve %s model %q: %w", requiredType.String(), rawRef, err)
	}
	writeRef := service.ModelWriteRef(rawRef, service.ModelReference(info))
	if writeRef == "" {
		return nil, fmt.Errorf("model %q resolved to an empty reference", rawRef)
	}
	return &writeRef, nil
}

func resolveCreateAuxEmbeddings(
	ctx context.Context,
	docEngine engine.DocEngine,
	tenantID string,
	sparseRef, multiVectorRef *string,
) (sparseOut, multiOut *string, err error) {
	needSparse := sparseRef != nil && strings.TrimSpace(*sparseRef) != ""
	needMulti := multiVectorRef != nil && strings.TrimSpace(*multiVectorRef) != ""
	if !needSparse && !needMulti {
		return nil, nil, nil
	}
	if err := checkAuxEmbeddingEngine(docEngine); err != nil {
		return nil, nil, err
	}
	modelCtx := permission.WithTenantID(ctx, tenantID)
	mf := service.NewModelFactory()
	if needSparse {
		sparseOut, err = resolveAuxEmbeddingRef(modelCtx, mf, *sparseRef, entity.ModelTypeSparse)
		if err != nil {
			return nil, nil, err
		}
	}
	if needMulti {
		multiOut, err = resolveAuxEmbeddingRef(modelCtx, mf, *multiVectorRef, entity.ModelTypeMultiVector)
		if err != nil {
			return nil, nil, err
		}
	}
	return sparseOut, multiOut, nil
}
