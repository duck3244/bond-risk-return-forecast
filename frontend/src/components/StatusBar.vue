<script setup lang="ts">
import { fetchHealth } from '../api'
import { useAsync } from '../useAsync'

// source 토글은 App 에서 내려받아 상위 상태로 공유한다.
defineProps<{ source: 'synthetic' | 'ecos' }>()
const emit = defineEmits<{ (e: 'update:source', v: 'synthetic' | 'ecos'): void }>()

const { data: health } = useAsync(fetchHealth)
</script>

<template>
  <div class="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-2 text-xs text-slate-500">
    <div class="flex items-center gap-2">
      <span
        class="inline-block h-2 w-2 rounded-full"
        :class="health?.status === 'ok' ? 'bg-emerald-500' : 'bg-slate-300'"
      />
      <span>API {{ health?.status ?? '…' }}</span>
      <span v-if="health" class="text-slate-400">
        · 기본기간 {{ health.default_start }} ~ {{ health.default_end }}
        · ECOS 키 {{ health.ecos_has_key ? '있음' : '없음' }}
      </span>
    </div>
    <label class="flex items-center gap-2">
      <span class="text-slate-400">데이터 소스</span>
      <select
        class="rounded border border-slate-300 px-2 py-1 text-slate-700"
        :value="source"
        :disabled="!health?.ecos_has_key"
        @change="emit('update:source', ($event.target as HTMLSelectElement).value as 'synthetic' | 'ecos')"
      >
        <option value="synthetic">synthetic (오프라인)</option>
        <option value="ecos">ecos (실데이터)</option>
      </select>
    </label>
  </div>
</template>
