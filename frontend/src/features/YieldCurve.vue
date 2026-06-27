<script setup lang="ts">
import { computed, toRef } from 'vue'
import { fetchYieldCurve } from '../api'
import { useAsync } from '../useAsync'
import { VChart } from '../charts'
import AsyncState from '../components/AsyncState.vue'

const props = defineProps<{ source: 'synthetic' | 'ecos' }>()
const sourceRef = toRef(props, 'source')

const { data, loading, error } = useAsync(
  () => fetchYieldCurve({ source: props.source }),
  [sourceRef],
)

const option = computed(() => {
  const d = data.value
  if (!d) return {}
  return {
    title: { text: `국고채 수익률곡선 · ${d.date}`, left: 'center', textStyle: { fontSize: 14 } },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => `${v?.toFixed(3)}%` },
    legend: { bottom: 0, data: ['관측(KTB)', 'Nelson-Siegel 적합'] },
    grid: { left: 48, right: 24, top: 48, bottom: 48 },
    xAxis: { type: 'value', name: '만기(년)', min: 0 },
    yAxis: { type: 'value', name: '수익률(%)', scale: true },
    series: [
      {
        name: '관측(KTB)',
        type: 'line',
        symbolSize: 8,
        data: d.maturities.map((m, i) => [m, d.observed[i]]),
      },
      {
        name: 'Nelson-Siegel 적합',
        type: 'line',
        smooth: true,
        symbol: 'none',
        data: d.fitted_maturities.map((m, i) => [m, d.fitted[i]]),
      },
    ],
  }
})
</script>

<template>
  <AsyncState :loading="loading" :error="error">
    <div class="space-y-4">
      <div class="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
        <VChart :option="option" autoresize style="height: 380px" />
      </div>
      <div v-if="data" class="flex flex-wrap gap-3 text-sm">
        <div class="rounded-xl bg-slate-50 px-4 py-2 ring-1 ring-slate-200">
          <span class="text-slate-400">Level β₀</span>
          <span class="ml-2 font-mono font-semibold">{{ data.ns_betas.level.toFixed(3) }}</span>
        </div>
        <div class="rounded-xl bg-slate-50 px-4 py-2 ring-1 ring-slate-200">
          <span class="text-slate-400">Slope β₁</span>
          <span class="ml-2 font-mono font-semibold">{{ data.ns_betas.slope.toFixed(3) }}</span>
        </div>
        <div class="rounded-xl bg-slate-50 px-4 py-2 ring-1 ring-slate-200">
          <span class="text-slate-400">Curvature β₂</span>
          <span class="ml-2 font-mono font-semibold">{{ data.ns_betas.curvature.toFixed(3) }}</span>
        </div>
      </div>
    </div>
  </AsyncState>
</template>
