<script setup lang="ts">
import { ref, shallowRef, type Component } from 'vue'
import StatusBar from './components/StatusBar.vue'
import YieldCurve from './features/YieldCurve.vue'
import CreditSurface from './features/CreditSurface.vue'
import SpreadForecast from './features/SpreadForecast.vue'
import CreditRisk from './features/CreditRisk.vue'
import Portfolio from './features/Portfolio.vue'

// 라우터 없이 상태 기반 탭(단일 사용자 MVP). 딥링크 필요해지면 vue-router 4 도입.
const TABS: { id: string; label: string; comp: Component }[] = [
  { id: 'curve', label: '📈 수익률곡선', comp: YieldCurve },
  { id: 'surface', label: '🗺️ 신용 surface', comp: CreditSurface },
  { id: 'spread', label: '🔮 스프레드 예측', comp: SpreadForecast },
  { id: 'risk', label: '🛡️ 신용위험', comp: CreditRisk },
  { id: 'portfolio', label: '⚖️ 위험배분', comp: Portfolio },
]

const active = ref(TABS[0].id)
const current = shallowRef<Component>(TABS[0].comp)
const source = ref<'synthetic' | 'ecos'>('synthetic')

function select(id: string) {
  active.value = id
  current.value = TABS.find((t) => t.id === id)!.comp
}
</script>

<template>
  <div class="min-h-screen bg-slate-50">
    <StatusBar v-model:source="source" />

    <header class="border-b border-slate-200 bg-white px-4 pt-4">
      <h1 class="text-xl font-bold text-slate-900">채권 위험조정수익 대시보드</h1>
      <p class="mb-3 text-sm text-slate-500">한국 국고채·회사채 risk-adjusted return · dev MVP</p>
      <nav class="flex flex-wrap gap-1">
        <button
          v-for="t in TABS"
          :key="t.id"
          type="button"
          class="rounded-t-lg px-4 py-2 text-sm font-medium transition-colors"
          :class="active === t.id
            ? 'bg-slate-50 text-brand ring-1 ring-slate-200 ring-b-0'
            : 'text-slate-500 hover:text-slate-800'"
          @click="select(t.id)"
        >
          {{ t.label }}
        </button>
      </nav>
    </header>

    <main class="mx-auto max-w-4xl px-4 py-6">
      <component :is="current" :source="source" />
    </main>

    <footer class="mx-auto max-w-4xl px-4 pb-10 text-center text-xs text-slate-400">
      분석·연구 참고용 · 투자 자문 아님 · 비3년 만기 스프레드는 모델 형상 확장
    </footer>
  </div>
</template>
