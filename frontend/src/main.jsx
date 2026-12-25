import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './fonts.css'
import './index.css'
import App from './App.jsx'

const start = () => createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

// Development only: synthetic CT/MRI endpoints until the backend has them (see src/mocks/studies.js).
// In a production build import.meta.env.DEV is false, so the mock is left out of the bundle.
if (import.meta.env.DEV && import.meta.env.VITE_MOCK_STUDIES === '1') {
  import('./mocks/studies.js').then(start)
} else {
  start()
}
