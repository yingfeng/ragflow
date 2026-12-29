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

import { ModelTreeSelect, ModelTypeMap } from '@/components/model-tree-select';
import {
  FormControl,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from '@/components/ui/form';
import { cn } from '@/lib/utils';
import { useFormContext } from 'react-hook-form';

type AuxFieldName = 'sparse_embd_id' | 'multivector_embd_id';

export function AuxEmbeddingModelItem({
  name,
  label,
  tooltip,
  testId,
  resourceTenantId,
}: {
  name: AuxFieldName;
  label: string;
  tooltip: string;
  testId: string;
  resourceTenantId?: string;
}) {
  const form = useFormContext();
  return (
    <FormField
      control={form.control}
      name={name}
      render={({ field }) => (
        <FormItem className={cn('items-center space-y-0')}>
          <div className={cn('flex items-center')}>
            <FormLabel
              tooltip={tooltip}
              className="text-sm whitespace-wrap w-1/4"
            >
              {label}
            </FormLabel>
            <div className="text-text-primary w-3/4">
              <FormControl>
                <ModelTreeSelect
                  modelTypes={ModelTypeMap[name]}
                  value={field.value ?? ''}
                  onChange={(value) => field.onChange(value ?? '')}
                  allowClear
                  placeholder={label}
                  resourceTenantId={resourceTenantId}
                  testId={testId}
                />
              </FormControl>
            </div>
          </div>
          <div className="flex pt-1">
            <div className="w-1/4"></div>
            <FormMessage />
          </div>
        </FormItem>
      )}
    />
  );
}
