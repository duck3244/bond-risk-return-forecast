<script setup lang="ts">
import { computed, ref, toRef } from 'vue'
import { fetchPortfolio } from '../api'
import { useAsync } from '../useAsync'
import { VChart } from '../charts'
import AsyncState from '../components/AsyncState.vue'

const props = defineProps<{ source: 'synthetic' | 'ecos' }>()
const sourceRef = toRef(props, 'source')
const universe = ref<'ktb' | 'corp'>('ktb')

const { data, loading, error } = useAsync(
  () => fetchPortfolio({ source: props.source, universe: universe.value }),
  [sourceRef, universe],
)

// 백엔드 evaluate_strategy 반환 키 → 표시 라벨
const METRICS: { key: string; label: string }[] = [
  { key: 'sharpe', label: 'Sharpe' },
  { key: 'sortino', label: 'Sortino' },
  { key: 'CVaR_5pct', label: 'CVaR 5%' },
  { key: 'max_drawdown', label: 'MaxDD' },
  { key: 'calmar', label: 'Calmar' },
  { key: 'ann_return', label: 'AnnRet' },
]

// 배분별 자산 가중치 누적막대
const option = computed(() => {
  const d = data.value
  if (!d) return {}
  const names = Object.keys(d.allocations)
  return {
    title: { text: '배분별 자산 가중치', left: 'center', textStyle: { fontSize: 14 } },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => `${(v * 100).toFixed(1)}%` },
    legend: { type: 'scroll', bottom: 0 },
    grid: { left: 48, right: 24, top: 48, bottom: 56 },
    xAxis: { type: 'category', data: names },
    yAxis: { type: 'value', name: '비중', axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)}%` } },
    series: d.assets.map((a, ai) => ({
      name: a,
      type: 'bar',
      stack: 'w',
      data: names.map((n) => d.allocations[n].weights[ai]),
    })),
  }
})

const fmt = (v: number | null | undefined, d = 3) =>
  v === null || v === undefined ? '—' : v.toFixed(d)
</script>

<template>
  <div class="space-y-4">
    <label class="flex items-center gap-3 text-sm text-slate-600">
      <span>유니버스</span>
      <select v-model="universe" class="rounded border border-slate-300 px-2 py-1">
        <option value="ktb">국고채(만기축)</option>
        <option value="corp">회사채(등급×만기 래더)</option>
      </select>
    </label>

    <AsyncState :loading="loading" :error="error">
      <div class="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
        <VChart :option="option" autoresize style="height: 340px" />
      </div>
      <div class="overflow-x-auto rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
        <table class="w-full text-sm">
          <thead>
            <tr class="text-left text-slate-400">
              <th class="py-1">배분</th>
              <th v-for="m in METRICS" :key="m.key" class="py-1 text-right">{{ m.label }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(a, name) in data?.allocations" :key="name" class="border-t border-slate-100">
              <td class="py-1 font-medium">{{ name }}</td>
              <td v-for="m in METRICS" :key="m.key" class="py-1 text-right font-mono">
                {{ fmt(a.metrics[m.key]) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </AsyncState>
  </div>
</template>
