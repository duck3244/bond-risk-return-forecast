import { ref, watch, type Ref } from 'vue'

// 단일 사용자 MVP 용 최소 비동기 로더(react-query 대체). loading/error/data 표준화 +
// deps 변경 시 자동 재요청. 전역 상태관리 라이브러리 없이 화면 독립적으로 동작.
export function useAsync<T>(fn: () => Promise<T>, deps: Ref<unknown>[] = []) {
  const data = ref<T | null>(null) as Ref<T | null>
  const loading = ref(false)
  const error = ref<string | null>(null)
  let seq = 0

  async function run() {
    const id = ++seq
    loading.value = true
    error.value = null
    try {
      const r = await fn()
      if (id === seq) data.value = r
    } catch (e) {
      if (id === seq) error.value = (e as Error).message
    } finally {
      if (id === seq) loading.value = false
    }
  }

  watch(deps, run, { immediate: true })
  return { data, loading, error, reload: run }
}
