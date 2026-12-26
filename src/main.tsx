import { createRoot } from 'react-dom/client';
import App from './App.tsx';
import { AppearanceProvider } from './context/AppearanceContext.tsx';
import './index.css';

createRoot(document.getElementById('root')!).render(
  <AppearanceProvider>
    <App />
  </AppearanceProvider>
);
