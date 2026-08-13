import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')

  // The FastAPI backend registers no CORS middleware, so the dev server proxies
  // /api to it. Browser requests therefore stay same-origin and the backend
  // needs no changes.
  const apiTarget = env.VITE_API_BASE_URL || 'http://localhost:8010'

  return {
    plugins: [react(), tailwindcss()],
    server: {
      proxy: {
        '/api': {
          target: apiTarget,
          changeOrigin: true,
        },
      },
    },
  }
})
