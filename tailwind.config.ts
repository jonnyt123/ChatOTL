import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./app/**/*.{ts,tsx}', './components/**/*.{ts,tsx}', './lib/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#090d14',
        panel: '#111923',
        line: '#2b3947',
        glow: '#59e6be',
      },
    },
  },
  plugins: [],
};

export default config;
