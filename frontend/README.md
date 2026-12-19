# AvicennaX frontend

React 19 + Vite 8 + Tailwind CSS 4. Plain JavaScript, no router and no state library: `src/App.jsx` picks the page.

| File | What it does |
|---|---|
| `src/components/` | One file per page or panel |
| `src/api.js` | Requests to the backend, with the login token |
| `src/i18n.js` | Interface text in Uzbek, Russian and English |
| `dist/` | The built app. It is committed, because `python main.py` serves it |

```bash
npm ci             # needs Node.js 20.19+ or 22.12+
npm run dev        # http://localhost:5173, sends API requests to http://localhost:8000
npx oxlint src     # lint
npm run build      # rebuild dist/; commit it with your src/ changes
```

How to start the backend is in the [main README](../README.md).
