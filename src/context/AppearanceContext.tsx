import React, { createContext, useContext, useEffect, useState } from 'react';
import {
  FigurePaletteId,
  getFigurePalette,
  getThemeTemplate,
  SurfacePaletteId,
  ThemeId,
  ThemeTemplate,
} from '../data/themes';

const LS_KEY = 'econometrica_appearance_v1';

interface AppearanceState {
  themeId: ThemeId;
  figurePaletteId: FigurePaletteId;
  surfacePaletteId: SurfacePaletteId;
  customPrimaryColor: string;
}

interface AppearanceContextValue extends AppearanceState {
  theme: ThemeTemplate;
  seriesColors: string[];
  setThemeId: (id: ThemeId) => void;
  setFigurePaletteId: (id: FigurePaletteId) => void;
  setSurfacePaletteId: (id: SurfacePaletteId) => void;
  setCustomPrimaryColor: (hex: string) => void;
  resetAppearance: () => void;
}

const DEFAULT_STATE: AppearanceState = {
  themeId: 'academic_navy',
  figurePaletteId: 'classic',
  surfacePaletteId: 'auto',
  customPrimaryColor: '',
};

const AppearanceContext = createContext<AppearanceContextValue | null>(null);

export const AppearanceProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [state, setState] = useState<AppearanceState>(() => {
    try {
      const raw = localStorage.getItem(LS_KEY);
      if (raw) {
        return { ...DEFAULT_STATE, ...JSON.parse(raw) };
      }
    } catch {
      // ignore storage errors
    }
    return DEFAULT_STATE;
  });

  useEffect(() => {
    document.documentElement.dataset.theme = state.themeId;
    try {
      localStorage.setItem(LS_KEY, JSON.stringify(state));
    } catch {
      // ignore storage errors
    }
  }, [state]);

  const theme = getThemeTemplate(state.themeId);
  const basePalette = getFigurePalette(state.figurePaletteId).colors;
  const seriesColors = state.customPrimaryColor
    ? [state.customPrimaryColor, ...basePalette.slice(1)]
    : [...basePalette];

  return (
    <AppearanceContext.Provider
      value={{
        ...state,
        theme,
        seriesColors,
        setThemeId: (themeId) => setState((s) => ({ ...s, themeId })),
        setFigurePaletteId: (figurePaletteId) => setState((s) => ({ ...s, figurePaletteId, customPrimaryColor: '' })),
        setSurfacePaletteId: (surfacePaletteId) => setState((s) => ({ ...s, surfacePaletteId })),
        setCustomPrimaryColor: (customPrimaryColor) => setState((s) => ({ ...s, customPrimaryColor })),
        resetAppearance: () => setState(DEFAULT_STATE),
      }}
    >
      {children}
    </AppearanceContext.Provider>
  );
};

export function useAppearance(): AppearanceContextValue {
  const ctx = useContext(AppearanceContext);
  if (!ctx) {
    throw new Error('useAppearance must be used inside AppearanceProvider');
  }
  return ctx;
}
