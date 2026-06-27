<script setup lang="ts">
import { ref, toRef } from 'vue'
import { fetchCreditRisk, type CreditRiskRow } from '../api'
import { useAsync } from '../useAsync'
import { VChart } from '../charts'
import AsyncState from '../components/AsyncState.vue'

const props = defineProps<{ source: 'synthetic' | 'ecos' }>()
const sourceRef = toRef(props, 'source')
const lgd = ref(0.6)

const { data, loading, error } = useAsync(
  () => fetchCreditRisk({ source: props.source, lgd: lgd.value }),
  [sourceRef, lgd],
)

const pct = (v: number) => `${(v * 100).toFixed(2)}%`
const mats = (rows: CreditRiskRow[]) => rows.map((r) => `${r.maturity}Y`)

// ① 스프레드 분해 — EL성분 + 위험프리미엄 누적막대(합 = 스프레드). '신용스프레드 퍼즐' 도식화.
function decompOption(grade: string, rows: CreditRiskRow[]) {
  return {
    title: { text: `${grade} · 스프레드 분해 (bp)`, left: 'center', textStyle: { fontSize: 13 } },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: (v: number) => `${v?.toFixed(1)} bp` },
    legend: { bottom: 0 },
    grid: { left: 56, right: 16, top: 40, bottom: 48 },
    xAxis: { type: 'category', data: mats(rows), name: '만기' },
    yAxis: { type: 'value', name: 'bp' },
    series: [
      { name: 'EL성분', type: 'bar', stack: 'sp', color: '#fbbf24', data: rows.map((r) => Math.round(r.el_spread_bp * 10) / 10) },
      { name: '위험프리미엄', type: 'bar', stack: 'sp', color: '#2563eb', data: rows.map((r) => Math.round(r.risk_premium_bp * 10) / 10) },
    ],
  }
}

// ② PD 비교 — 시장PD(위험중립) vs 등급PD(실세계). 격차 = 위험·유동성 프리미엄.
function pdOption(grade: string, rows: CreditRiskRow[]) {
  return {
    title: { text: `${grade} · PD 비교 (%)`, left: 'center', textStyle: { fontSize: 13 } },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => `${v?.toFixed(2)}%` },
    legend: { bottom: 0 },
    grid: { left: 56, right: 16, top: 40, bottom: 48 },
    xAxis: { type: 'category', data: mats(rows), name: '만기' },
    yAxis: { type: 'value', name: 'PD(%)' },
    series: [
      { name: '시장PD(위험중립)', type: 'line', smooth: true, color: '#ef4444', data: rows.map((r) => Math.round(r.pd_market_rn * 1000) / 10) },
      { name: '등급PD(실세계)', type: 'line', smooth: true, color: '#10b981', data: rows.map((r) => Math.round(r.pd_rating * 1000) / 10) },
    ],
  }
}
</script>

<template>
  <div class="space-y-4">
    <label class="flex items-center gap-3 text-sm text-slate-600">
      <span>LGD (부도시 손실률)</span>
      <input v-model.number="lgd" type="range" min="0.1" max="1" step="0.05" class="w-48" />
      <span class="font-mono">{{ lgd.toFixed(2) }}</span>
    </label>

    <AsyncState :loading="loading" :error="error">
      <div
        v-for="(rows, grade) in data?.items"
        :key="grade"
        class="space-y-3 rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200"
      >
        <h3 class="font-semibold text-slate-800">{{ grade }}</h3>

        <!-- 도식화: 스프레드 분해 + PD 비교 -->
        <div class="grid gap-4 md:grid-cols-2">
          <VChart :option="decompOption(grade, rows)" autoresize style="height: 280px" />
          <VChart :option="pdOption(grade, rows)" autoresize style="height: 280px" />
        </div>

        <table class="w-full text-sm">
          <thead>
            <tr class="text-left text-slate-400">
              <th class="py-1">만기</th>
              <th class="py-1 text-right">스프레드(bp)</th>
              <th class="py-1 text-right">시장PD(위험중립)</th>
              <th class="py-1 text-right">등급PD(실세계)</th>
              <th class="py-1 text-right">EL성분(bp)</th>
              <th class="py-1 text-right">위험프리미엄(bp)</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in rows" :key="r.maturity" class="border-t border-slate-100">
              <td class="py-1 font-mono">{{ r.maturity }}Y</td>
              <td class="py-1 text-right font-mono">{{ r.spread_bp.toFixed(1) }}</td>
              <td class="py-1 text-right font-mono">{{ pct(r.pd_market_rn) }}</td>
              <td class="py-1 text-right font-mono">{{ pct(r.pd_rating) }}</td>
              <td class="py-1 text-right font-mono">{{ r.el_spread_bp.toFixed(1) }}</td>
              <td class="py-1 text-right font-mono font-semibold">{{ r.risk_premium_bp.toFixed(1) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="text-xs text-slate-400">
        ⚠️ 등급 PD = 글로벌 proxy(한국 보정 아님), 시장 PD = 위험중립(실세계 PD 과대). 격차 ≈ 위험·유동성 프리미엄.
      </p>
    </AsyncState>
  </div>
</template>
