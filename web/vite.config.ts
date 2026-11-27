import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// https://vite.dev/config/
export default defineConfig(({ mode }) => ({
  plugins: [react()],
  // the end-to-end build serves only the made-up fixture data (see e2e/make-fixtures.mjs), not the real data
  publicDir: mode === 'e2e' ? 'e2e/fixtures/public' : 'public',
  test: {
    exclude: ['e2e/**', 'node_modules/**'],
  },
}))
