import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./app/**/*.{ts,tsx}', './components/**/*.{ts,tsx}', './lib/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#080b12',
        panel: '#101522',
        line: '#202838',
        glow: '#62f5ff',
      },
    },
  },
  plugins: [],
};

export default config;
