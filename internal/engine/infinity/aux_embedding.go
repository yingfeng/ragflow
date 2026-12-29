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
	"fmt"

	"ragflow/internal/common"

	infinity "github.com/infiniflow/infinity-go-sdk"
)

const (
	sparseBMPIndexName = "q_sparse_bmp_idx"
)

// batchAuxEmbeddingPresence reports whether a chunk batch carries sparse and/or
// multi-vector payloads. Sparse and multi-vector embeddings are Infinity-only
// and are stored in dedicated columns independent of q_<dim>_vec.
func batchAuxEmbeddingPresence(chunks []map[string]interface{}) (wantSparse, wantMulti bool) {
	for _, chunk := range chunks {
		if !wantSparse {
			if _, ok := common.ParseSparseVector(chunk[common.SparseVectorColumnName]); ok {
				wantSparse = true
			}
		}
		if !wantMulti {
			if mv := common.ParseMultiVector(chunk[common.MultiVectorColumnName]); len(mv) > 0 {
				wantMulti = true
			}
		}
		if wantSparse && wantMulti {
			break
		}
	}
	return wantSparse, wantMulti
}

// ensureAuxEmbeddingColumns adds q_sparse (with BMP index) and/or q_multivector
// (SCALAR_U8 compressed storage, reranker-only — intentionally no ANN index) to
// an Infinity chunk table when a batch needs them. TypeOptions travels through
// ColumnDefinition.Comment's internal "infinity:type_options=" prefix so the
// Thrift ColumnDef wire format needs no schema change.
func (e *Engine) ensureAuxEmbeddingColumns(table *infinity.Table, columns map[string]bool, wantSparse, wantMulti bool) error {
	if wantSparse && !columns[common.SparseVectorColumnName] {
		schema := infinity.TableSchema{
			&infinity.ColumnDefinition{
				Name:     common.SparseVectorColumnName,
				DataType: fmt.Sprintf("sparse,%d,float,int32", common.SparseVectorDim),
			},
		}
		if _, err := table.AddColumns(schema); err != nil {
			return fmt.Errorf("failed to add sparse column %s: %w", common.SparseVectorColumnName, err)
		}
		columns[common.SparseVectorColumnName] = true
	}
	if wantMulti && !columns[common.MultiVectorColumnName] {
		schema := infinity.TableSchema{
			&infinity.ColumnDefinition{
				Name:        common.MultiVectorColumnName,
				DataType:    fmt.Sprintf("multivector,%d,float", common.MultiVectorDim),
				TypeOptions: "STORAGE=SCALAR_U8, MIN=-1, MAX=1",
			},
		}
		if _, err := table.AddColumns(schema); err != nil {
			return fmt.Errorf("failed to add multivector column %s: %w", common.MultiVectorColumnName, err)
		}
		columns[common.MultiVectorColumnName] = true
	}
	if wantSparse {
		_, err := table.CreateIndex(
			sparseBMPIndexName,
			infinity.NewIndexInfo(common.SparseVectorColumnName, infinity.IndexTypeBMP, map[string]string{
				"block_size":    "8",
				"compress_type": "compress",
			}),
			infinity.ConflictTypeIgnore,
			"",
		)
		if err != nil {
			return fmt.Errorf("failed to create BMP index on %s: %w", common.SparseVectorColumnName, err)
		}
	}
	return nil
}
