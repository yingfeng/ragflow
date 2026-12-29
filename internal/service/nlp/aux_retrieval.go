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
	"context"
	"fmt"
	"strings"

	"ragflow/internal/common"
	"ragflow/internal/engine/types"
	"ragflow/internal/entity/models"
)

// DefaultAuxCandidatePool is the coarse-recall pool size fused and MaxSim-reranked.
const DefaultAuxCandidatePool = 100

// Named auxiliary retrieval methods selectable by API callers (Infinity only).
// Every method builds its coarse candidates from the enabled recall legs and
// optionally reranks them by exact MaxSim (FUSION('match_tensor')).
const (
	AuxMethodAuto                     = "auto"
	AuxMethodBM25                     = "bm25"
	AuxMethodBMSparse                 = "bm25_sparse"
	AuxMethodBM25MultiVector          = "bm25_multivector"
	AuxMethodBMSparseMultiVector      = "bm25_sparse_multivector"
	AuxMethodSparse                   = "sparse"
	AuxMethodSparseMultiVector        = "sparse_multivector"
	AuxMethodDenseBM25                = "dense_bm25"
	AuxMethodDenseBM25MultiVector     = "dense_bm25_multivector"
	AuxMethodDenseBMSparseMultiVector = "dense_bm25_sparse_multivector"
)

// AuxSearchPlan describes which recall legs and which final rerank stage a
// retrieval method uses.
type AuxSearchPlan struct {
	BM25              bool
	Sparse            bool
	Dense             bool
	MultiVectorRerank bool
}

// ResolveAuxSearchPlan maps a method name to its execution plan. An empty
// string resolves to "auto" (all available legs + MaxSim rerank), preserving
// the original default behaviour. Unknown names are rejected so callers do not
// silently fall back to a different ranking.
func ResolveAuxSearchPlan(method string) (AuxSearchPlan, error) {
	switch strings.ToLower(strings.TrimSpace(method)) {
	case "", AuxMethodAuto:
		return AuxSearchPlan{BM25: true, Sparse: true, Dense: true, MultiVectorRerank: true}, nil
	case AuxMethodBM25:
		return AuxSearchPlan{BM25: true}, nil
	case AuxMethodBMSparse:
		return AuxSearchPlan{BM25: true, Sparse: true}, nil
	case AuxMethodBM25MultiVector:
		return AuxSearchPlan{BM25: true, MultiVectorRerank: true}, nil
	case AuxMethodBMSparseMultiVector:
		return AuxSearchPlan{BM25: true, Sparse: true, MultiVectorRerank: true}, nil
	case AuxMethodSparse:
		return AuxSearchPlan{Sparse: true}, nil
	case AuxMethodSparseMultiVector:
		return AuxSearchPlan{Sparse: true, MultiVectorRerank: true}, nil
	case AuxMethodDenseBM25:
		return AuxSearchPlan{BM25: true, Dense: true}, nil
	case AuxMethodDenseBM25MultiVector:
		return AuxSearchPlan{BM25: true, Dense: true, MultiVectorRerank: true}, nil
	case AuxMethodDenseBMSparseMultiVector:
		return AuxSearchPlan{BM25: true, Sparse: true, Dense: true, MultiVectorRerank: true}, nil
	default:
		return AuxSearchPlan{}, fmt.Errorf("unknown auxiliary search method %q", method)
	}
}

// AuxRetrievalModels holds optional query-side encoders bound to a dataset.
type AuxRetrievalModels struct {
	Sparse      *models.EmbeddingModel
	MultiVector *models.EmbeddingModel
}

var defaultAuxRetrievalModelResolver func(ctx context.Context, kbIDs []string) (*AuxRetrievalModels, error)

// SetAuxRetrievalModelResolver installs the dataset->auxiliary-embedding-model
// lookup from the service composition layer (nlp cannot import service due to
// an import cycle).
func SetAuxRetrievalModelResolver(fn func(ctx context.Context, kbIDs []string) (*AuxRetrievalModels, error)) {
	defaultAuxRetrievalModelResolver = fn
}

// encodeAuxQuery encodes the query text on the query side ("query": true) via
// ModelDriver.Embed directly so Lextok tokenization/truncation happens entirely
// inside the sidecar (not via cl100k pre-trimming).
func encodeAuxQuery(ctx context.Context, m *models.EmbeddingModel, question string) (*models.EmbeddingData, error) {
	if m == nil || m.ModelDriver == nil || m.ModelName == nil {
		return nil, fmt.Errorf("auxiliary query embedding model is not initialized")
	}
	out, err := m.ModelDriver.Embed(ctx, m.ModelName, models.EmbedRequest{
		Texts: []string{question},
		Query: true,
	}, m.APIConfig, nil, nil)
	if err != nil {
		return nil, err
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("auxiliary embedding returned no data for query")
	}
	return &out[0], nil
}

func buildSparseMatchFromData(col string, data *models.EmbeddingData, topN int) *types.MatchSparseExpr {
	if data == nil || data.Sparse == nil {
		return nil
	}
	sv, ok := common.NormalizeSparseVector(data.Sparse.Indices, data.Sparse.Values)
	if !ok {
		return nil
	}
	return &types.MatchSparseExpr{
		VectorColumnName: col,
		Indices:          sv.Indices,
		Values:           sv.Values,
		DistanceType:     "ip",
		TopN:             topN,
	}
}

func buildAuxRRFFusion(topN int) *types.FusionExpr {
	return &types.FusionExpr{
		Method:       "rrf",
		TopN:         topN,
		FusionParams: map[string]interface{}{},
	}
}

// buildTensorRerankFusion builds a FUSION('match_tensor') stage that performs
// exact MaxSim over the top kCandidates coarse candidates:
//   - budget_rerank=true + k_candidates=K caps the coarse pool at K (in
//     budget_rerank=false mode Infinity scores every candidate and ignores
//     k_candidates);
//   - alpha=0 disables relative coarse-score pruning;
//   - beta=0 disables early exit so all K candidates are MaxSim-scored exactly.
func buildTensorRerankFusion(queryTensor [][]float64, kCandidates, topN int) *types.FusionExpr {
	if topN < kCandidates {
		topN = kCandidates
	}
	return &types.FusionExpr{
		Method: "match_tensor",
		TopN:   topN,
		FusionParams: map[string]interface{}{
			"field":         common.MultiVectorColumnName,
			"query_tensor":  queryTensor,
			"budget_rerank": true,
			"k_candidates":  kCandidates,
			"alpha":         0,
			"beta":          0,
		},
	}
}

// assembleAuxMatchExprs builds the ordered engine expression chain for one
// auxiliary search plan: enabled recall legs first, an RRF fusion when more
// than one leg is present, and a final exact-MaxSim rerank over the coarse
// candidate pool when requested.
func assembleAuxMatchExprs(plan AuxSearchPlan, matchText interface{}, sparseExpr *types.MatchSparseExpr, denseExpr interface{}, queryTensor [][]float64, candidatePool int) []interface{} {
	exprs := make([]interface{}, 0, 5)
	if plan.BM25 && matchText != nil {
		exprs = append(exprs, matchText)
	}
	if plan.Sparse && sparseExpr != nil {
		exprs = append(exprs, sparseExpr)
	}
	if plan.Dense && denseExpr != nil {
		exprs = append(exprs, denseExpr)
	}
	if len(exprs) >= 2 {
		exprs = append(exprs, buildAuxRRFFusion(candidatePool))
	}
	if plan.MultiVectorRerank && len(queryTensor) > 0 && len(exprs) > 0 {
		exprs = append(exprs, buildTensorRerankFusion(queryTensor, candidatePool, candidatePool))
	}
	return exprs
}
