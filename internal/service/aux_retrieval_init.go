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

package service

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"ragflow/internal/dao"
	"ragflow/internal/engine"
	"ragflow/internal/permission"
	"ragflow/internal/service/nlp"
)

func init() {
	nlp.SetAuxRetrievalModelResolver(func(ctx context.Context, kbIDs []string) (*nlp.AuxRetrievalModels, error) {
		if len(kbIDs) == 0 || dao.DB == nil {
			return nil, nil
		}
		kbDAO := dao.NewKnowledgebaseDAO()
		var sparseRefs, multiRefs []string
		seenSparse := map[string]string{}
		seenMulti := map[string]string{}
		for _, kbID := range kbIDs {
			kbID = strings.TrimSpace(kbID)
			if kbID == "" {
				continue
			}
			kb, err := kbDAO.GetByID(ctx, dao.DB, kbID)
			if err != nil || kb == nil {
				if err == nil {
					continue
				}
				// A missing/legacy dataset without the column surfaces as a query
				// error; treat unreadable rows as non-participating only on NotFound.
				if dao.IsNotFoundErr(err) {
					continue
				}
				return nil, fmt.Errorf("load dataset %s for auxiliary retrieval: %w", kbID, err)
			}
			if kb.SparseEmbdID != nil {
				if ref := strings.TrimSpace(*kb.SparseEmbdID); ref != "" {
					if _, ok := seenSparse[ref]; !ok {
						seenSparse[ref] = kb.TenantID
						sparseRefs = append(sparseRefs, ref)
					}
				}
			}
			if kb.MultiVectorEmbdID != nil {
				if ref := strings.TrimSpace(*kb.MultiVectorEmbdID); ref != "" {
					if _, ok := seenMulti[ref]; !ok {
						seenMulti[ref] = kb.TenantID
						multiRefs = append(multiRefs, ref)
					}
				}
			}
		}
		if len(sparseRefs) == 0 && len(multiRefs) == 0 {
			return nil, nil
		}
		if engine.GetEngineType() != string(engine.EngineInfinity) {
			return nil, errors.New("sparse and multivector retrieval are only supported on the Infinity document engine")
		}
		if len(sparseRefs) > 1 || len(multiRefs) > 1 {
			return nil, errors.New("cannot combine sparse/multivector retrieval across datasets that use different embedding models")
		}
		mf := NewModelFactory()
		res := &nlp.AuxRetrievalModels{}
		if len(sparseRefs) == 1 {
			ref := sparseRefs[0]
			modelCtx := ctx
			if tid := seenSparse[ref]; tid != "" {
				modelCtx = permission.WithTenantID(ctx, tid)
			}
			sm, err := mf.NewAuxEmbeddingModel(modelCtx, ref)
			if err != nil {
				return nil, fmt.Errorf("resolve sparse query model %q: %w", ref, err)
			}
			res.Sparse = sm
		}
		if len(multiRefs) == 1 {
			ref := multiRefs[0]
			modelCtx := ctx
			if tid := seenMulti[ref]; tid != "" {
				modelCtx = permission.WithTenantID(ctx, tid)
			}
			mm, err := mf.NewAuxEmbeddingModel(modelCtx, ref)
			if err != nil {
				return nil, fmt.Errorf("resolve multivector query model %q: %w", ref, err)
			}
			res.MultiVector = mm
		}
		return res, nil
	})
}
