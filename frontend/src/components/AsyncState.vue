<script setup lang="ts">
// 로딩/에러 상태를 표준화하는 슬롯 래퍼. 정상이면 기본 슬롯을 렌더.
defineProps<{ loading: boolean; error: string | null }>()
</script>

<template>
  <div
    v-if="loading"
    class="rounded-2xl bg-white p-6 text-center text-slate-500 shadow-sm ring-1 ring-slate-200"
  >
    불러오는 중…
  </div>
  <div
    v-else-if="error"
    class="rounded-2xl bg-rose-50 p-4 text-sm text-rose-700 ring-1 ring-rose-200"
  >
    오류: {{ error }}
  </div>
  <slot v-else />
</template>
