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
	"testing"

	"ragflow/internal/entity"
)

func TestDatasetAuxEmbeddingMigration(t *testing.T) {
	db := openMigrationTestDB(t)
	if err := db.Exec("CREATE TABLE knowledgebase (id TEXT PRIMARY KEY, embd_id TEXT)").Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Exec("INSERT INTO knowledgebase (id, embd_id) VALUES ('kb1', 'model1')").Error; err != nil {
		t.Fatal(err)
	}
	if err := db.Migrator().CreateTable(&entity.DatabaseVersion{}); err != nil {
		t.Fatal(err)
	}
	if err := recordVersion(db, 30, "Previous sync poll schema"); err != nil {
		t.Fatal(err)
	}
	if needed, err := NeedsMigration(t.Context(), db, false); err != nil || !needed {
		t.Fatalf("upgrade needed = %v, err = %v", needed, err)
	}
	if err := Migrate(t.Context(), db); err != nil {
		t.Fatal(err)
	}
	for _, col := range []string{"SparseEmbdID", "MultiVectorEmbdID"} {
		if !db.Migrator().HasColumn(&entity.Knowledgebase{}, col) {
			t.Fatalf("upgrade did not add knowledgebase column %s", col)
		}
	}
	if err := addDatasetAuxEmbedding(t.Context(), db); err != nil {
		t.Fatalf("migration must be idempotent: %v", err)
	}
	var row struct {
		SparseEmbdID      *string
		MultiVectorEmbdID *string
	}
	if err := db.Table("knowledgebase").Where("id = ?", "kb1").Take(&row).Error; err != nil {
		t.Fatal(err)
	}
	if row.SparseEmbdID != nil || row.MultiVectorEmbdID != nil {
		t.Fatalf("existing row must keep NULL auxiliary models, got %+v", row)
	}
}
