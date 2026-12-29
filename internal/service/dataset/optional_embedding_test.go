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
	"testing"

	"ragflow/internal/common"
	"ragflow/internal/dao"
	"ragflow/internal/entity"
	"ragflow/internal/service"
)

// CreateDataset must leave EmbdID empty when embedding_model is omitted, empty,
// or whitespace — even when the tenant has a valid default dense model configured.
func TestCreateDataset_NoEmbeddingDoesNotAutoBindTenantDefault(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input *string
	}{
		{name: "omitted", input: nil},
		{name: "empty string", input: sptr("")},
		{name: "whitespace", input: sptr("   ")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db := setupServiceTestDB(t)
			pushServiceDB(t, db)
			insertCreateDatasetTenant(t, "tenant-1")

			// Seed a valid tenant default embedding model; a regression that
			// auto-fills the default would bind "model-default".
			if err := db.Create(&entity.TenantModelProvider{
				ID: "provider-def", UserID: "tenant-1", TenantID: "tenant-1", ProviderName: "OpenAI",
			}).Error; err != nil {
				t.Fatalf("create model provider: %v", err)
			}
			if err := db.Create(&entity.TenantModelInstance{
				ID: "instance-def", ProviderID: "provider-def", InstanceName: "default", Status: "active", Extra: "{}",
			}).Error; err != nil {
				t.Fatalf("create model instance: %v", err)
			}
			if err := db.Create(&entity.TenantModel{
				ID: "model-default", ProviderID: "provider-def", InstanceID: "instance-def",
				ModelName: "default-embedding", ModelType: int(entity.ModelTypeEmbedding), Status: "active", Extra: "{}",
			}).Error; err != nil {
				t.Fatalf("create embedding model: %v", err)
			}
			if err := db.Model(&entity.UserTenant{}).
				Where("user_id = ? AND tenant_id = ?", "tenant-1", "tenant-1").
				Updates(map[string]interface{}{"embd_id": "model-default", "tenant_embd_id": "model-default"}).Error; err != nil {
				t.Fatalf("configure tenant default embedding: %v", err)
			}

			res, code, err := testDatasetCreateService(t).CreateDataset(
				withDatasetTestContext(t.Context(), "tenant-1", "tenant-1"),
				&service.CreateDatasetRequest{
					Name:           "bm25-only-" + tc.name,
					ParserID:       sptr("general"),
					ParseType:      iptr(1),
					EmbeddingModel: tc.input,
				},
			)
			if err != nil || code != common.CodeSuccess {
				t.Fatalf("CreateDataset = (code=%d, err=%v), want success", code, err)
			}
			if got := res["embedding_model"]; got != "" {
				t.Fatalf("response embedding_model = %#v, want empty string", got)
			}
			persisted, err := dao.NewKnowledgebaseDAO().GetByID(t.Context(), db, res["id"].(string))
			if err != nil {
				t.Fatalf("get created dataset: %v", err)
			}
			if persisted.EmbdID != "" || persisted.TenantEmbdID != nil {
				t.Fatalf("persisted embd_id=%q tenant_embd_id=%v, want both empty/nil", persisted.EmbdID, persisted.TenantEmbdID)
			}
		})
	}
}

// UpdateDataset with embedding_model="" must clear a previously bound dense
// model (not revert to the old value), while keeping sparse/multivector bindings.
func TestUpdateDataset_ClearDenseEmbeddingKeepsAuxModels(t *testing.T) {
	db := setupDatasetUpdateTestDB(t)
	pushServiceDB(t, db)
	insertDatasetUpdateKB(t, "kb-1", "tenant-1", "Original")

	tenantEmbd := "BAAI/bge-large-zh-v1.5@Builtin"
	sparseID := "sparse-model-ref"
	multiID := "multi-model-ref"
	if err := db.Model(&entity.Knowledgebase{}).Where("id = ?", "kb-1").Updates(map[string]interface{}{
		"tenant_embd_id":      tenantEmbd,
		"sparse_embd_id":      sparseID,
		"multivector_embd_id": multiID,
	}).Error; err != nil {
		t.Fatalf("seed dense + aux bindings: %v", err)
	}

	empty := ""
	ctx := withDatasetTestContext(t.Context(), "tenant-1", "tenant-1")
	_, code, err := testDatasetUpdateService(t).UpdateDataset(ctx, "kb-1", service.UpdateDatasetRequest{
		EmbeddingModel: &empty,
	})
	if err != nil || code != common.CodeSuccess {
		t.Fatalf("UpdateDataset(clear dense) = (code=%d, err=%v), want success", code, err)
	}

	persisted, err := dao.NewKnowledgebaseDAO().GetByID(ctx, db, "kb-1")
	if err != nil {
		t.Fatalf("get dataset: %v", err)
	}
	if persisted.EmbdID != "" || persisted.TenantEmbdID != nil {
		t.Fatalf("embd_id=%q tenant_embd_id=%v, want cleared", persisted.EmbdID, persisted.TenantEmbdID)
	}
	if persisted.SparseEmbdID == nil || *persisted.SparseEmbdID != sparseID {
		t.Fatalf("sparse_embd_id = %v, want %q preserved", persisted.SparseEmbdID, sparseID)
	}
	if persisted.MultiVectorEmbdID == nil || *persisted.MultiVectorEmbdID != multiID {
		t.Fatalf("multivector_embd_id = %v, want %q preserved", persisted.MultiVectorEmbdID, multiID)
	}
}
