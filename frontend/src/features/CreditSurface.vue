<script setup lang="ts">
import { computed, ref, toRef } from 'vue'
import { fetchCreditSurface } from '../api'
import { useAsync } from '../useAsync'
import { VChart } from '../charts'
import AsyncState from '../components/AsyncState.vue'

const props = defineProps<{ source: 'synthetic' | 'ecos' }>()
const sourceRef = toRef(props, 'source')
const slopeK = ref(0.5)

const { data, loading, error } = useAsync(
  () => fetchCreditSurface({ source: props.source, slope_k: slopeK.value }),
  [sourceRef, slopeK],
)

// 등급(행) × 만기(열) 히트맵 — 값=최신 스프레드(bp)
const option = computed(() => {
  const d = data.value
  if (!d) return {}
  const cells: [number, number, number][] = []
  let max = 0
  d.grades.forEach((g, gi) => {
    d.maturities.forEach((_, mi) => {
      const v = d.spreads_bp[g]?.latest[mi] ?? 0
      max = Math.max(max, v)
      cells.push([mi, gi, Math.round(v * 10) / 10])
    })
  })
  return {
    title: { text: `신용스프레드 surface · ${d.date} (bp)`, left: 'center', textStyle: { fontSize: 14 } },
    tooltip: { position: 'top' },
    grid: { left: 60, right: 24, top: 48, bottom: 64 },
    xAxis: { type: 'category', data: d.maturities.map((m) => `${m}Y`), name: '만기' },
    yAxis: { type: 'category', data: d.grades, name: '등급' },
    visualMap: { min: 0, max, calculable: true, orient: 'horizontal', left: 'center', bottom: 8 },
    series: [
      {
        type: 'heatmap',
        data: cells,
        label: { show: true, formatter: (p: any) => p.value[2] },
      },
    ],
  }
})
</script>

<template>
  <div class="space-y-4">
    <label class="flex items-center gap-3 text-sm text-slate-600">
      <span>스프레드 기간구조 형상 slope_k</span>
      <input v-model.number="slopeK" type="range" min="0" max="1.5" step="0.1" class="w-48" />
      <span class="font-mono">{{ slopeK.toFixed(1) }}</span>
    </label>
    <AsyncState :loading="loading" :error="error">
      <div class="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
        <VChart :option="option" autoresize style="height: 360px" />
      </div>
      <p class="text-xs text-slate-400">
        ⚠️ 3년물만 실측, 그 외 만기는 3년 앵커 × 형상 모델(<code>(m/3)^k</code>)로 확장.
      </p>
    </AsyncState>
  </div>
</template>
