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

package models

import (
	"reflect"
	"testing"
)

func TestNormalizeAuxModelTypes(t *testing.T) {
	for _, in := range [][]string{{"embedding", "sparse"}, {"sparse"}, {"embedding", "sparse", "sparse"}} {
		if got := normalizeModelTypes(in); !reflect.DeepEqual(got, []string{"embedding", "sparse"}) {
			t.Fatalf("normalizeModelTypes(%v) = %v, want [embedding sparse]", in, got)
		}
	}
	if got := normalizeModelTypes([]string{"multivector"}); !reflect.DeepEqual(got, []string{"embedding", "multivector"}) {
		t.Fatalf("normalizeModelTypes([multivector]) = %v", got)
	}
}
