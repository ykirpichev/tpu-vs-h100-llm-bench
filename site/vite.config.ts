import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  base: process.env.BASE_PATH ?? '/',
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': path.resolve(import.meta.dirname, './src') },
  },
  build: {
    rollupOptions: {
      input: [path.resolve(import.meta.dirname, 'index.html'), path.resolve(import.meta.dirname, 'speculative-decoding/index.html')],
    },
  },
  server: { host: '0.0.0.0', port: 5717 },
  preview: { host: '0.0.0.0', port: 5717 },
})
