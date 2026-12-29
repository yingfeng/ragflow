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

package migration

import (
	"context"

	"gorm.io/gorm"
)

func init() {
	register("Add sparse and multivector embedding models to dataset", addDatasetAuxEmbedding)
}

type datasetAuxEmbeddingColumns struct {
	SparseEmbdID      *string `gorm:"column:sparse_embd_id;size:128"`
	MultiVectorEmbdID *string `gorm:"column:multivector_embd_id;size:128"`
}

func (datasetAuxEmbeddingColumns) TableName() string { return "knowledgebase" }

func addDatasetAuxEmbedding(ctx context.Context, db *gorm.DB) error {
	m := db.WithContext(ctx).Migrator()
	model := &datasetAuxEmbeddingColumns{}
	if !m.HasTable(model) {
		return nil
	}
	if !m.HasColumn(model, "SparseEmbdID") {
		if err := m.AddColumn(model, "SparseEmbdID"); err != nil {
			return err
		}
	}
	if !m.HasColumn(model, "MultiVectorEmbdID") {
		if err := m.AddColumn(model, "MultiVectorEmbdID"); err != nil {
			return err
		}
	}
	return nil
}
