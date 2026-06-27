<script setup lang="ts">
import { computed, ref, toRef } from 'vue'
import { fetchSpreadForecast } from '../api'
import { useAsync } from '../useAsync'
import { VChart } from '../charts'
import AsyncState from '../components/AsyncState.vue'

const props = defineProps<{ source: 'synthetic' | 'ecos' }>()
const sourceRef = toRef(props, 'source')
const horizon = ref(20)
const kind = ref<'ridge' | 'gbr'>('ridge')

const { data, loading, error } = useAsync(
  () => fetchSpreadForecast({ source: props.source, horizon: horizon.value, kind: kind.value }),
  [sourceRef, horizon, kind],
)

const fmt = (v: number | null | undefined, d = 2) =>
  v === null || v === undefined ? '—' : v.toFixed(d)

const short = (col: string) => col.replace('SPREAD_', '').replace('_bp', '')

// 그래프 공통: 등급×만기 컬럼(x축) × 모형(grouped bar)
const cols = computed(() => (data.value ? Object.keys(data.value.grades) : []))
const modelNames = computed(() => {
  const set = new Set<string>()
  const d = data.value
  if (d) for (const c of Object.keys(d.grades)) Object.keys(d.grades[c].models).forEach((m) => set.add(m))
  return [...set]
})

// ① RMSE(bp) 모형 비교 — 낮을수록 우수
const rmseOption = computed(() => {
  const d = data.value
  if (!d) return {}
  return {
    title: { text: `RMSE(bp) · 모형 비교 (h=${d.horizon})`, left: 'center', textStyle: { fontSize: 14 } },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => (v == null ? '—' : v.toFixed(2)) },
    legend: { bottom: 0 },
    grid: { left: 48, right: 24, top: 48, bottom: 56 },
    xAxis: { type: 'category', data: cols.value.map(short), axisLabel: { rotate: 30 } },
    yAxis: { type: 'value', name: 'RMSE(bp)', scale: true },
    series: modelNames.value.map((name) => ({
      name,
      type: 'bar',
      data: cols.value.map((c) => d.grades[c].models[name]?.rmse_bp ?? null),
    })),
  }
})

// ② 방향정확도 — 높을수록 우수(0.5=무작위). RandomWalk 는 Δ=0 이라 신호 없음(null).
const dirOption = computed(() => {
  const d = data.value
  if (!d) return {}
  return {
    title: { text: '방향정확도 · 모형 비교', left: 'center', textStyle: { fontSize: 14 } },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => (v == null ? '—' : v.toFixed(3)) },
    legend: { bottom: 0 },
    grid: { left: 48, right: 24, top: 48, bottom: 56 },
    xAxis: { type: 'category', data: cols.value.map(short), axisLabel: { rotate: 30 } },
    yAxis: { type: 'value', name: '정확도', min: 0, max: 1 },
    series: [
      ...modelNames.value.map((name) => ({
        name,
        type: 'bar',
        data: cols.value.map((c) => d.grades[c].models[name]?.dir_acc ?? null),
      })),
      {
        name: '무작위(0.5)',
        type: 'line',
        symbol: 'none',
        lineStyle: { type: 'dashed', color: '#94a3b8' },
        data: cols.value.map(() => 0.5),
      },
    ],
  }
})
</script>

<template>
  <div class="space-y-4">
    <div class="flex flex-wrap items-center gap-4 text-sm text-slate-600">
      <label class="flex items-center gap-2">
        <span>horizon(일)</span>
        <input v-model.number="horizon" type="range" min="1" max="120" step="1" class="w-40" />
        <span class="font-mono">{{ horizon }}</span>
      </label>
      <label class="flex items-center gap-2">
        <span>ML 모형</span>
        <select v-model="kind" class="rounded border border-slate-300 px-2 py-1">
          <option value="ridge">ridge</option>
          <option value="gbr">gbr</option>
        </select>
      </label>
    </div>

    <AsyncState :loading="loading" :error="error">
      <!-- 도식화: 모형별 RMSE · 방향정확도 -->
      <div class="grid gap-4 md:grid-cols-2">
        <div class="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
          <VChart :option="rmseOption" autoresize style="height: 320px" />
        </div>
        <div class="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
          <VChart :option="dirOption" autoresize style="height: 320px" />
        </div>
      </div>

      <!-- 상세 표 -->
      <div
        v-for="(g, col) in data?.grades"
        :key="col"
        class="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200"
      >
        <div class="mb-2 flex items-baseline justify-between">
          <h3 class="font-semibold text-slate-800">{{ col }}</h3>
          <span class="text-xs text-slate-400">n_test = {{ g.n_test }}</span>
        </div>
        <table class="w-full text-sm">
          <thead>
            <tr class="text-left text-slate-400">
              <th class="py-1">모형</th>
              <th class="py-1 text-right">RMSE(bp)</th>
              <th class="py-1 text-right">방향정확도</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(m, name) in g.models" :key="name" class="border-t border-slate-100">
              <td class="py-1 font-mono">{{ name }}</td>
              <td class="py-1 text-right font-mono">{{ fmt(m.rmse_bp) }}</td>
              <td class="py-1 text-right font-mono">{{ fmt(m.dir_acc, 3) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </AsyncState>
  </div>
</template>
