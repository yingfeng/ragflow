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

package common

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

const (
	// SparseVectorColumnName stores SPLADE-style sparse vectors on Infinity.
	SparseVectorColumnName = "q_sparse"
	// MultiVectorColumnName stores per-token embeddings for late-interaction rerank.
	MultiVectorColumnName = "q_multivector"
	// SparseVectorDim is the folded vocabulary width of linkup-racine-sparse.
	// vocab_fold scatters into 50370 canonical slots (44143 unique values), so
	// the column width must stay 50370.
	SparseVectorDim = 50370
	// MultiVectorDim is the projected token embedding width of linkup-racine-late.
	MultiVectorDim = 64
)

// SparseVector is the engine-independent sparse vector payload stored on a chunk row.
type SparseVector struct {
	Indices []int     `json:"indices"`
	Values  []float64 `json:"values"`
}

// NormalizeSparseVector sorts indices strictly ascending, sums duplicate indices,
// drops zero/NaN/Inf weights and negative indices. Returns false when no entries remain.
func NormalizeSparseVector(indices []int, values []float64) (SparseVector, bool) {
	type pair struct {
		idx int
		val float64
	}
	pairs := make([]pair, 0, len(indices))
	for i, idx := range indices {
		if idx < 0 || i >= len(values) {
			continue
		}
		v := values[i]
		if v == 0 || math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		pairs = append(pairs, pair{idx: idx, val: v})
	}
	if len(pairs) == 0 {
		return SparseVector{}, false
	}
	sort.Slice(pairs, func(i, j int) bool { return pairs[i].idx < pairs[j].idx })
	out := SparseVector{Indices: make([]int, 0, len(pairs)), Values: make([]float64, 0, len(pairs))}
	for _, p := range pairs {
		n := len(out.Indices)
		if n > 0 && out.Indices[n-1] == p.idx {
			out.Values[n-1] += p.val
			continue
		}
		out.Indices = append(out.Indices, p.idx)
		out.Values = append(out.Values, p.val)
	}
	return out, len(out.Indices) > 0
}

func toIntSlice(v any) ([]int, bool) {
	switch s := v.(type) {
	case []int:
		return append([]int(nil), s...), true
	case []any:
		out := make([]int, 0, len(s))
		for _, item := range s {
			switch n := item.(type) {
			case int:
				out = append(out, n)
			case int64:
				out = append(out, int(n))
			case float64:
				out = append(out, int(n))
			default:
				return nil, false
			}
		}
		return out, true
	case []float64:
		out := make([]int, 0, len(s))
		for _, n := range s {
			out = append(out, int(n))
		}
		return out, true
	default:
		return nil, false
	}
}

func toFloatSlice(v any) ([]float64, bool) {
	switch s := v.(type) {
	case []float64:
		return append([]float64(nil), s...), true
	case []float32:
		out := make([]float64, 0, len(s))
		for _, f := range s {
			out = append(out, float64(f))
		}
		return out, true
	case []any:
		out := make([]float64, 0, len(s))
		for _, item := range s {
			switch n := item.(type) {
			case float64:
				out = append(out, n)
			case float32:
				out = append(out, float64(n))
			case int:
				out = append(out, float64(n))
			default:
				return nil, false
			}
		}
		return out, true
	default:
		return nil, false
	}
}

// ParseSparseVector coerces a chunk field (struct or JSON-decoded map) into a
// normalized SparseVector. ok is false when the field is missing or empty.
func ParseSparseVector(v any) (SparseVector, bool) {
	switch sv := v.(type) {
	case SparseVector:
		return NormalizeSparseVector(sv.Indices, sv.Values)
	case *SparseVector:
		if sv == nil {
			return SparseVector{}, false
		}
		return NormalizeSparseVector(sv.Indices, sv.Values)
	case map[string]any:
		idx, ok1 := toIntSlice(sv["indices"])
		val, ok2 := toFloatSlice(sv["values"])
		if !ok1 || !ok2 {
			return SparseVector{}, false
		}
		return NormalizeSparseVector(idx, val)
	default:
		return SparseVector{}, false
	}
}

// ParseMultiVector coerces a chunk field into [][]float64, or nil when absent/empty.
func ParseMultiVector(v any) [][]float64 {
	switch m := v.(type) {
	case [][]float64:
		out := make([][]float64, 0, len(m))
		for _, row := range m {
			if len(row) > 0 {
				out = append(out, append([]float64(nil), row...))
			}
		}
		if len(out) == 0 {
			return nil
		}
		return out
	case [][]float32:
		out := make([][]float64, 0, len(m))
		for _, row := range m {
			f := make([]float64, len(row))
			for i, x := range row {
				f[i] = float64(x)
			}
			if len(f) > 0 {
				out = append(out, f)
			}
		}
		if len(out) == 0 {
			return nil
		}
		return out
	case []any:
		out := make([][]float64, 0, len(m))
		for _, row := range m {
			if f, ok := toFloatSlice(row); ok && len(f) > 0 {
				out = append(out, f)
			}
		}
		if len(out) == 0 {
			return nil
		}
		return out
	default:
		return nil
	}
}

// HasAuxEmbeddingColumn reports whether key names the sparse or multivector column.
func HasAuxEmbeddingColumn(key string) bool {
	return key == SparseVectorColumnName || key == MultiVectorColumnName
}

// VectorColumnName returns the storage column name for a dense vector of the
// given dimension. All search backends (elasticsearch, infinity, opensearch,
// vastbase, oceanbase, serenedb) and the indexing/query code use this single
// convention, whose format is "q_<dim>_vec".
func VectorColumnName(dim int) string {
	return fmt.Sprintf("q_%d_vec", dim)
}

// IsVectorColumn reports whether key names a dense-vector column. A key matches
// when it has the "q_" prefix and the "_vec" suffix — equivalent to
// HasPrefix(key, "q_") && HasSuffix(key, "_vec"). Engine-internal shadow columns
// such as "q_<dim>_vec_n" (SereneDB normalization) are therefore correctly
// excluded. Use VectorColumnDim to recover the dimension from a matching key.
func IsVectorColumn(key string) bool {
	return strings.HasPrefix(key, "q_") && strings.HasSuffix(key, "_vec")
}

// PutVectorColumn stores vector in row under the storage column its dimension
// names. A saved page snapshot and the engine row it describes then carry the
// vector the same way, which is what lets a restore copy it back instead of
// asking a model to derive a new one.
func PutVectorColumn(row map[string]any, vector []float64) {
	if row == nil || len(vector) == 0 {
		return
	}
	row[VectorColumnName(len(vector))] = vector
}

// VectorColumnDim extracts the dimension from a vector-column name. It returns
// ok=false when key is not a vector column (IsVectorColumn is false) or its
// embedded dimension is not a valid non-negative integer.
func VectorColumnDim(key string) (int, bool) {
	if !IsVectorColumn(key) {
		return 0, false
	}
	const prefix = "q_"
	const suffix = "_vec"
	// Guard the empty-middle edge ("q_vec" passes IsVectorColumn but has no
	// dimension to parse); without this the substring below would panic.
	if len(key) < len(prefix)+len(suffix) {
		return 0, false
	}
	n, err := strconv.Atoi(key[len(prefix) : len(key)-len(suffix)])
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
}
