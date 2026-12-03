import basicSsl from '@vitejs/plugin-basic-ssl'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The phone's copy of the site, for filming a walker (npm run phone). Phones only allow the camera on
// HTTPS pages, so it has a self-signed certificate, which the phone warns about once.
//
// It is open to everyone on the Wi-Fi. So it serves the built files and not a development server, and
// it passes on only what the phone needs: never the Archive.
export default defineConfig({
  plugins: [react(), basicSsl()],
  build: { outDir: 'dist-phone' },
  preview: {
    host: true,
    port: Number(process.env.SWALKER_PHONE_PORT ?? 5174), // same as the backend's phone_port
    strictPort: true, // the QR code names this port
    proxy: { '^/api/capture/[0-9a-f]{32}/(status|frame|video)$': 'http://localhost:8000' },
  },
})
