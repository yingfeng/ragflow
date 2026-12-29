/*
 *  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

import { TitleChunkerMethod } from '../../constant/pipeline';
import { transformTitleChunkerParams } from '../../utils';
import { FormSchema } from './index';
import { transformApiResponseToForm } from './hook';
import {
  transformApiConfigToForm,
  transformFormConfigToApi,
} from '@/utils/pipeline-operator';

describe('title chunk token cap', () => {
  it.each([128, 512, 8000])('accepts cap %i', (cap) => {
    const values = transformApiResponseToForm({
      method: TitleChunkerMethod.Group,
      chunk_token_cap: cap,
    });
    expect(FormSchema.safeParse(values).success).toBe(true);
  });

  it.each([-1, 0, 1, 127, 8001])('rejects cap %i', (cap) => {
    const values = transformApiResponseToForm({
      method: TitleChunkerMethod.Group,
      chunk_token_cap: cap,
    });
    expect(FormSchema.safeParse(values).success).toBe(false);
  });

  it.each([false, 'many', [], {}])('rejects non-numeric cap %p', (cap) => {
    const values = transformApiResponseToForm({
      method: TitleChunkerMethod.Group,
    });
    expect(
      FormSchema.safeParse({ ...values, hierarchyChunkTokenCap: cap }).success,
    ).toBe(false);
  });

  it('defaults an absent cap to 512', () => {
    const values = transformApiResponseToForm({
      method: TitleChunkerMethod.Hierarchy,
    });
    expect(values.hierarchyChunkTokenCap).toBe(512);
    expect(values.groupChunkTokenCap).toBe(512);
    expect(
      transformTitleChunkerParams(FormSchema.parse(values)).chunk_token_cap,
    ).toBe(512);
  });
});

describe('title chunk overlap', () => {
  it('round trips overlapped_percent between the form (0-90) and DSL (0-1)', () => {
    for (const operator of ['TitleChunker', 'ManualChunker']) {
      const loaded = transformApiConfigToForm(operator, {
        method: 'group',
        hierarchy: 0,
        levels: [['^# ']],
        overlapped_percent: 0.3,
      });
      expect(loaded.overlapped_percent).toBe(30);
      const parsed = FormSchema.parse(transformApiResponseToForm(loaded));
      const saved = transformFormConfigToApi(operator, parsed);
      if (operator === 'TitleChunker') {
        expect(saved.overlapped_percent).toBeCloseTo(0.3);
      } else {
        expect(saved).not.toHaveProperty('overlapped_percent');
      }
    }
  });

  it('defaults overlap to 0 and rejects out-of-range values', () => {
    const values = transformApiResponseToForm({
      method: TitleChunkerMethod.Hierarchy,
    });
    expect(values.overlapped_percent).toBe(0);
    expect(FormSchema.safeParse(values).success).toBe(true);
    expect(FormSchema.safeParse({ ...values, overlapped_percent: 91 }).success).toBe(false);
    expect(FormSchema.safeParse({ ...values, overlapped_percent: -1 }).success).toBe(false);
  });
});
