import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 단일 사용자 MVP: dev 에선 /api 를 FastAPI(127.0.0.1:8000)로 프록시해 동일 출처처럼 붙는다
// → CORS 불필요. 프론트 코드는 항상 '/api/...' 로 호출(src/api.ts).
// 백엔드 엔드포인트는 루트(/yield-curve 등)이므로 rewrite 로 '/api' 접두를 제거한다.
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ''),
      },
    },
  },
})
